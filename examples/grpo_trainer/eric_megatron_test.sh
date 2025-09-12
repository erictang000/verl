set -x

# bash examples/grpo_trainer/eric_megatron_test.sh --config-name ppo_megatron_trainer.yaml
export CUDA_DEVICE_MAX_CONNECTIONS=1 # For megatron communication/computation overlapping
export HYDRA_FULL_ERROR=1

gsm8k_train_path=$HOME/data/verl/gsm8k/train.parquet
gsm8k_test_path=$HOME/data/verl/gsm8k/test.parquet

train_files="['$gsm8k_train_path']"
test_files="['$gsm8k_test_path']"

MEGATRON_TP=1
MEGATRON_PP=4

uv run --isolated --extra mcore -m verl.trainer.main_ppo --config-path config \
    --config-name 'ppo_megatron_trainer.yaml'\
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=128 \
    data.max_prompt_length=1024 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=Qwen/Qwen3-0.6B \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.profiler.enable=True \
    actor_rollout_ref.actor.profiler.tool=torch \
    actor_rollout_ref.actor.profiler.ranks=[0] \
    actor_rollout_ref.actor.profiler.save_path=/mnt/cluster_storage/megatron_prof/ \
    actor_rollout_ref.actor.profiler.tool_config.torch.step_start=0 \
    actor_rollout_ref.actor.profiler.tool_config.torch.step_end=1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=$MEGATRON_PP \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=$MEGATRON_TP \
    actor_rollout_ref.actor.megatron.use_mbridge=True \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=$MEGATRON_PP \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=$MEGATRON_TP \
    actor_rollout_ref.ref.megatron.use_mbridge=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_grpo_example_gsm8k_math' \
    trainer.experiment_name="deepseek_llm_7b_math_megatron_tp${MEGATRON_TP}_pp${MEGATRON_PP}" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 $@
