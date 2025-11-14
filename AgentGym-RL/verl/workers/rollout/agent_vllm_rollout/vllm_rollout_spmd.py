# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The vllm_rollout_spmd that supports high-version vLLM (0.7.0+) with SPMD inference
This version is adapted for AgentGym-RL framework to support Qwen3 and other modern models.
Combines verl-agent's modern vLLM support with AgentGym's environment interaction logic.
"""

import logging
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from typing import Any, Dict, List, Union

import numpy as np
import torch
import torch.distributed
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.distributed import parallel_state as vllm_ps

from verl import DataProto
from verl.third_party.vllm import vllm_version
from verl.utils.model import compute_position_id_with_mask
from verl.utils.torch_functional import pad_sequence_to_length
from verl.utils.agentgym.client import init_env_client
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.schemas import RolloutHandler, Message, _pre_process_inputs

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _repeat_interleave(value: Union[torch.Tensor, np.ndarray], repeats: int) -> Union[torch.Tensor, List[Any]]:
    if isinstance(value, torch.Tensor):
        return value.repeat_interleave(repeats, dim=0)
    else:
        return np.repeat(value, repeats, axis=0)


class vLLMRollout(BaseRollout):
    def __init__(
        self,
        model_path: str,
        rollout_config: DictConfig,
        agentgym_config: DictConfig,
        tokenizer,
        model_hf_config,
        **kwargs
    ):
        """A vLLM rollout supporting high-version vLLM (0.7.0+) with SPMD inference.
        
        This is the SPMD mode implementation for vLLM >= 0.7.0.
        For vLLM <= 0.6.3, use vllm_rollout.py instead (loaded automatically by __init__.py).

        Args:
            model_path: Path to the model (for SPMD mode)
            rollout_config: Rollout configuration
            agentgym_config: AgentGym environment configuration
            tokenizer: The task/model tokenizer
            model_hf_config: The huggingface config to initialize the generating model in vllm
            **kwargs: Additional arguments (e.g., trust_remote_code, device_mesh, lora_kwargs)
        """
        super().__init__()
        self.config = rollout_config
        self.agentgym_config = agentgym_config
        assert not (not rollout_config.enforce_eager and rollout_config.free_cache_engine), \
            "disable CUDA graph (enforce_eager = False) if free cache engine"

        # Disable PyTorch expandable segments for vLLM compatibility
        # See: https://github.com/pytorch/pytorch/issues/147851
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")

        tensor_parallel_size = self.config.get("tensor_model_parallel_size", 1)
        assert tensor_parallel_size <= torch.distributed.get_world_size(), \
            "tensor parallel size should be less than or equal to the world size"
        max_num_batched_tokens = self.config.get("max_num_batched_tokens", 8192)

        if kwargs.get("train_tp") is not None:
            # deployed with megatron
            os.environ["CUDA_TIMER_STREAM_KAFKA_ENABLE"] = "0"
            os.environ["MEGATRON_IMPORT_TIMERS"] = "0"
            if vllm_version in ("0.5.4", "0.6.3"):
                train_tp = kwargs.get("train_tp")
                num_tp_per_train_tp = train_tp // tensor_parallel_size
                vllm_ps.initialize_parallel_state(
                    tensor_model_parallel_size=tensor_parallel_size,
                    num_tp_per_train_tp=num_tp_per_train_tp
                )
            else:
                vllm_ps.initialize_model_parallel(tensor_model_parallel_size=tensor_parallel_size)

        # Handle rope scaling and max position embeddings
        rope_scaling_config = getattr(model_hf_config, "rope_scaling", None)
        if not rope_scaling_config:
            max_position_embeddings = None
            if hasattr(model_hf_config, "max_position_embeddings"):
                max_position_embeddings = model_hf_config.max_position_embeddings
            elif hasattr(model_hf_config, "llm_config") and hasattr(model_hf_config.llm_config, "max_position_embeddings"):
                max_position_embeddings = model_hf_config.llm_config.max_position_embeddings
            elif hasattr(model_hf_config, "text_config") and hasattr(model_hf_config.text_config, "max_position_embeddings"):
                max_position_embeddings = model_hf_config.text_config.max_position_embeddings
            if max_position_embeddings is None:
                raise ValueError("max_position_embeddings not found in model_hf_config")

            assert max_position_embeddings >= rollout_config.prompt_length + rollout_config.response_length, \
                "model context length should be greater than total sequence length"

        max_model_len = int(rollout_config.max_model_len or rollout_config.prompt_length + rollout_config.response_length)

        # Auto-adjust max_num_batched_tokens for chunked prefill
        enable_chunked_prefill = self.config.get("enable_chunked_prefill", False)
        if enable_chunked_prefill and max_num_batched_tokens < max_model_len:
            logger.warning(
                f"Chunked prefill enabled but max_num_batched_tokens ({max_num_batched_tokens}) < "
                f"max_model_len ({max_model_len}). Auto-adjusting max_num_batched_tokens to {max_model_len}"
            )
            max_num_batched_tokens = max_model_len

        trust_remote_code = kwargs.get("trust_remote_code", False)
        load_format = "dummy" if rollout_config.load_format.startswith("dummy") else rollout_config.load_format

        limit_mm_per_prompt = None
        if rollout_config.get("limit_images", None):
            limit_mm_per_prompt = {"image": rollout_config.get("limit_images")}

        lora_kwargs = kwargs.pop('lora_kwargs', {})
        self.lora_kwargs = lora_kwargs
        
        # Copy engine kwargs to avoid modifying the config
        engine_kwargs = {} if "engine_kwargs" not in rollout_config or "vllm" not in rollout_config.engine_kwargs \
            else OmegaConf.to_container(deepcopy(rollout_config.engine_kwargs.vllm))
        engine_kwargs = {key: val for key, val in engine_kwargs.items() if val is not None}

        # Initialize vLLM engine with SPMD support (vLLM >= 0.7.0)
        self.inference_engine = LLM(
            model=model_path,
            enable_sleep_mode=True,
            tensor_parallel_size=tensor_parallel_size,
            distributed_executor_backend="external_launcher",
            dtype=rollout_config.dtype,
            enforce_eager=rollout_config.enforce_eager,
            gpu_memory_utilization=rollout_config.gpu_memory_utilization,
            disable_custom_all_reduce=True,
            disable_mm_preprocessor_cache=True,
            limit_mm_per_prompt=limit_mm_per_prompt,
            skip_tokenizer_init=False,
            max_model_len=max_model_len,
            load_format=load_format,
            disable_log_stats=rollout_config.disable_log_stats,
            max_num_batched_tokens=max_num_batched_tokens,
            enable_chunked_prefill=enable_chunked_prefill,
            enable_prefix_caching=True,
            trust_remote_code=trust_remote_code,
            seed=rollout_config.get("seed", 0),
            **lora_kwargs,
            **engine_kwargs,
        )

        # Offload vllm model to reduce peak memory usage
        self.inference_engine.sleep(level=1)
        
        kwargs = dict(
            n=1,
            logprobs=1,  # can be set to 0 and let actor to recompute
            max_tokens=rollout_config.response_length,
        )

        if vllm_version != "0.3.1":
            kwargs["detokenize"] = False

        # Supporting adding any sampling params from the config file
        for k in rollout_config.keys():
            if hasattr(SamplingParams(), str(k)):
                kwargs[k] = rollout_config.get(k)
        kwargs["n"] = 1  # because we have repeated task n times

        print(f"kwargs: {kwargs}")
        self.sampling_params = SamplingParams(**kwargs)

        self.pad_token_id = tokenizer.pad_token_id
        self.tokenizer = tokenizer

    @contextmanager
    def update_sampling_params(self, **kwargs):
        # update sampling params
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(self.sampling_params, key):
                    old_value = getattr(self.sampling_params, key)
                    old_sampling_params_args[key] = old_value
                    setattr(self.sampling_params, key, value)
        yield
        # roll back to previous sampling params
        for key, value in old_sampling_params_args.items():
            setattr(self.sampling_params, key, value)

    def preprocess_prompt_to_rollout_handler(self, prompts: DataProto, n: int) -> List[RolloutHandler]:
        assert "raw_prompt" in prompts.non_tensor_batch.keys(), \
            "raw_prompt is not in non_tensor_batch, need to set data.return_raw_chat=True"
        handler_list = []
        for i, raw_prompt in enumerate(prompts.non_tensor_batch["raw_prompt"]):
            for _ in range(n):
                # only keep not pad part
                input_ids = _pre_process_inputs(self.pad_token_id, prompts.batch['input_ids'][i])
                attention_mask = _pre_process_inputs(0, prompts.batch['attention_mask'][i])
                position_ids = compute_position_id_with_mask(torch.tensor(attention_mask)).tolist()
                handler = RolloutHandler(
                    messages=[
                        Message(role=prompt["role"], content=prompt["content"]) for prompt in raw_prompt
                    ],
                    task_name=prompts.non_tensor_batch["item_id"][i].split("_")[0],
                    item_id=int(prompts.non_tensor_batch["item_id"][i].split("_")[-1]),
                    score=0,
                    done=False,
                    input_ids=list(input_ids),
                    prompt_ids=list(input_ids),
                    response_ids=[],
                    attention_mask=list(attention_mask),
                    prompt_attention_mask=list(attention_mask),
                    response_attention_mask=[],
                    position_ids=list(position_ids),
                    prompt_position_ids=list(position_ids),
                    response_position_ids=[],
                    loss_mask=[0] * len(input_ids),
                    prompt_loss_mask=[0] * len(input_ids),
                    response_loss_mask=[],
                    max_response_len=self.config.response_length,
                    max_model_len=min(
                        self.config.max_model_len,
                        self.config.prompt_length + self.config.response_length
                    )
                )
                assert len(handler.input_ids) == len(handler.attention_mask) == len(handler.position_ids) == len(handler.loss_mask), \
                    f"RolloutHandler has mismatched length: input_ids={len(handler.input_ids)}, " \
                    f"attention_mask={len(handler.attention_mask)}, position_ids={len(handler.position_ids)}, " \
                    f"loss_mask={len(handler.loss_mask)}"
                handler_list.append(handler)
        return handler_list

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        # Wake up inference engine for SPMD mode
        if hasattr(self.inference_engine, 'wake_up'):
            self.inference_engine.wake_up()
        
        global_steps = prompts.meta_info.get('global_steps', None)
        max_rounds = prompts.meta_info.get('max_rounds', 10)
        cur_device = prompts.batch["input_ids"].device

        do_sample = prompts.meta_info.get('do_sample', True)
        if not do_sample:
            kwargs = {
                'best_of': 1,
                'top_p': 1.0,
                'top_k': -1,
                'min_p': 0.0,
                'temperature': 0,
                'n': 1  # if greedy, only 1 response
            }

        # repeat for self.config.n times to rollout
        batch_size = prompts.batch['input_ids'].size(0)
        batch_size *= self.config.n
        rollout_handler_ls = self.preprocess_prompt_to_rollout_handler(prompts, n=self.config.n)
        env_clients = [init_env_client(self.agentgym_config) for _ in range(batch_size)]
        time.sleep(self.config.send_interval)  # take a break before sending request
        
        all_done_flag = False
        for idx, rollout_handler in enumerate(rollout_handler_ls):
            try:
                env_clients[idx].reset(rollout_handler.item_id)
                task = env_clients[idx].observe()
                rollout_handler.add_user_message(self.tokenizer, task)
            except Exception as e:
                # Catch all exceptions, not just TimeoutError
                print(f"Reset Error: {e}. item id = {rollout_handler.item_id}")
                rollout_handler.done = True
                rollout_handler.score = 0

        rounds = 0
        task_rounds = [0] * batch_size
        rollout_bar = tqdm(
            total=max_rounds,
            desc="Running rounds",
            disable=torch.distributed.get_rank() != 0
        )

        def agent_step(i, idx):
            content = self.tokenizer.decode(response_ids[i], skip_special_tokens=True)
            rollout_handler_ls[idx].add_assistant_message(self.tokenizer, content)
            task_rounds[idx] += 1
            try:
                step_output = env_clients[idx].step(content)
                state, rollout_handler_ls[idx].score, rollout_handler_ls[idx].done = (
                    step_output.state,
                    step_output.reward,
                    step_output.done,
                )
                rollout_handler_ls[idx].add_user_message(self.tokenizer, state)
                return step_output.done
            except Exception as e:
                rollout_handler_ls[idx].score = 0
                rollout_handler_ls[idx].done = True
                print(f"Rollout step Error: {e} item id = {rollout_handler_ls[idx].item_id}")
                return True

        while rounds < max_rounds and not all_done_flag:
            # get generation prompt
            generation_prompt_idxs = []
            not_done_idxs = []
            for idx, rollout_handler in enumerate(rollout_handler_ls):
                if not rollout_handler.done:
                    generation_prompt_idxs.append(rollout_handler.get_generation_prompt(self.tokenizer))
                    not_done_idxs.append(idx)

            rollout_bar.set_description(
                f"Rounds {rounds + 1}/{max_rounds} | Active agents per gpu: {len(not_done_idxs)}"
            )
            
            # Only generate if there are active agents
            if len(not_done_idxs) > 0:
                # users can customize different sampling_params at different run
                with self.update_sampling_params(**kwargs):
                    output = self.inference_engine.generate(
                        prompts=None,
                        prompt_token_ids=generation_prompt_idxs,
                        sampling_params=self.sampling_params,
                        use_tqdm=False
                    )
                
                response_ids = [out.outputs[0].token_ids for out in output]
                time.sleep(self.config.send_interval)  # take a break before sending request
                
                with ThreadPoolExecutor(max_workers=len(not_done_idxs)) as executor:
                    step_dones = list(executor.map(
                        lambda args: agent_step(*args),
                        [(i, idx) for i, idx in enumerate(not_done_idxs)]
                    ))
                    all_done_flag = all(step_dones)
            else:
                # All agents are done
                all_done_flag = True
            
            rounds += 1
            rollout_bar.update(1)

        # process ids
        rollout_bar.close()
        response_ids, response_attention_mask, response_position_ids, response_loss_mask = [], [], [], []
        scores, messages = [], []

        for rollout_handler in rollout_handler_ls:
            # check length
            rollout_handler.truncate_output_ids()
            assert len(rollout_handler.input_ids) == len(rollout_handler.attention_mask) == \
                   len(rollout_handler.position_ids) == len(rollout_handler.loss_mask), \
                f"Rollout Handler has different length of {len(rollout_handler.input_ids)=}, " \
                f"{len(rollout_handler.attention_mask)=}, {len(rollout_handler.position_ids)=}, " \
                f"{len(rollout_handler.loss_mask)=}"
            assert len(rollout_handler.input_ids) <= self.config.max_model_len, \
                f"Rollout Handler has sequence length {len(rollout_handler.input_ids)} > " \
                f"max_sequence_length {self.config.max_model_len}"

            response_ids.append(torch.tensor(
                rollout_handler.response_ids, dtype=torch.int, device=cur_device
            ))
            response_attention_mask.append(torch.tensor(
                rollout_handler.response_attention_mask, dtype=torch.int, device=cur_device
            ))
            response_position_ids.append(torch.tensor(
                rollout_handler.response_position_ids, dtype=torch.int, device=cur_device
            ))
            response_loss_mask.append(torch.tensor(
                rollout_handler.response_loss_mask, dtype=torch.int, device=cur_device
            ))
            scores.append(rollout_handler.score)
            messages.append(rollout_handler.messages)

        # pad to length
        response_ids = pad_sequence(response_ids, batch_first=True, padding_value=self.pad_token_id)
        if response_ids.shape[1] < self.config.response_length:
            response_ids = pad_sequence_to_length(response_ids, self.config.response_length, self.pad_token_id)
        response_attention_mask = pad_sequence(response_attention_mask, batch_first=True, padding_value=0)
        if response_attention_mask.shape[1] < self.config.response_length:
            response_attention_mask = pad_sequence_to_length(response_attention_mask, self.config.response_length, 0)
        response_loss_mask = pad_sequence(response_loss_mask, batch_first=True, padding_value=0)
        if response_loss_mask.shape[1] < self.config.response_length:
            response_loss_mask = pad_sequence_to_length(response_loss_mask, self.config.response_length, 0)
        
        response_length = response_ids.size(1)
        delta_position_ids = torch.arange(1, response_length + 1, device=cur_device)
        delta_position_ids = delta_position_ids.unsqueeze(0).repeat(batch_size, 1)
        
        input_ids = prompts.batch['input_ids']  # (bs, prompt_length)
        prompt_length = input_ids.size(-1)
        # left-padded attention_mask
        attention_mask = prompts.batch['attention_mask']
        position_ids = prompts.batch['position_ids']
        input_ids = input_ids.repeat_interleave(self.config.n, dim=0)
        attention_mask = attention_mask.repeat_interleave(self.config.n, dim=0)
        position_ids = position_ids.repeat_interleave(self.config.n, dim=0)
        response_position_ids = position_ids[:, -1:] + delta_position_ids

        seq = torch.cat((input_ids, response_ids), dim=-1)
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)
        position_ids = torch.cat((position_ids, response_position_ids), dim=-1)
        response_mask = response_loss_mask

        reward_tensor = torch.zeros_like(response_ids, dtype=torch.float32)  # (bs, response_length)
        valid_response_length = attention_mask[:, prompt_length:].sum(dim=-1)
        for i in range(len(scores)):
            reward_tensor[i, valid_response_length[i].item() - 1] = scores[i]

        if global_steps:
            try:
                os.makedirs(
                    os.path.join(self.config.rollout_log_dir, f"step{global_steps}"),
                    exist_ok=True
                )
                with open(
                    os.path.join(
                        self.config.rollout_log_dir,
                        f"step{global_steps}/{torch.distributed.get_rank()}.json"
                    ), "w"
                ) as f:
                    json_msg = []
                    for idx, msgs in enumerate(messages):
                        records = {
                            "item_id": rollout_handler_ls[idx].item_id,
                            "conversations": [msg.to_dict() for msg in msgs],
                            "reward": scores[idx]
                        }
                        json_msg.append(records)
                    json.dump(json_msg, f, ensure_ascii=True, indent=4)
            except Exception as e:
                print(e)

        # close clients
        for client in env_clients:
            try:
                client.close()
            except Exception as e:
                print(f"Error during closing env: {e}")

        batch = TensorDict(
            {
                'prompts': input_ids,
                'responses': response_ids,
                'input_ids': seq,
                'attention_mask': attention_mask,
                'position_ids': position_ids,
                'response_mask': response_mask,
                'scores': reward_tensor,
                'task_rounds': torch.tensor(task_rounds, dtype=torch.float32).to(input_ids.device),
                'task_scores': reward_tensor
            },
            batch_size=batch_size
        )
        
        # Prepare non_tensor_batch for return
        non_tensor_batch = {}
        if hasattr(prompts, 'non_tensor_batch') and prompts.non_tensor_batch:
            # Repeat non_tensor_batch items if needed
            for key, value in prompts.non_tensor_batch.items():
                if key not in ['raw_prompt', 'item_id']:  # Skip already processed items
                    if isinstance(value, np.ndarray):
                        non_tensor_batch[key] = np.repeat(value, self.config.n, axis=0)
                    elif isinstance(value, list):
                        non_tensor_batch[key] = [item for item in value for _ in range(self.config.n)]
                    else:
                        non_tensor_batch[key] = value

        # Sleep inference engine to save memory
        if hasattr(self.inference_engine, 'sleep'):
            self.inference_engine.sleep(level=1)

        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)
