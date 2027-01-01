import math
import sys

import numpy as np
import pytest
from torch.optim import SGD

from ludwig.features.number_feature import NumberInputFeature, NumberOutputFeature
from ludwig.modules.lr_scheduler import decay_registry, LRScheduler
from ludwig.schema.encoders.base import DenseEncoderConfig
from ludwig.schema.features.number_feature import ECDNumberOutputFeatureConfig, NumberInputFeatureConfig
from ludwig.schema.lr_scheduler import LRSchedulerConfig
from ludwig.utils.metric_utils import TrainerMetric
from ludwig.utils.trainer_utils import get_new_progress_tracker


def test_lr_scheduler_warmup_decay():
    total_steps = 10000
    steps_per_checkpoint = 1000
    base_lr = 1.0
    warmup_fraction = 0.1

    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))

    const_optimizer = SGD(module.parameters(), lr=base_lr)
    const_config = LRSchedulerConfig(warmup_evaluations=0)
    const_scheduler = LRScheduler(
        config=const_config,
        optimizer=const_optimizer,
        steps_per_checkpoint=steps_per_checkpoint,
        total_steps=total_steps,
    )

    linear_optimizer = SGD(module.parameters(), lr=base_lr)
    linear_config = LRSchedulerConfig(warmup_fraction=warmup_fraction, decay="linear")
    linear_scheduler = LRScheduler(
        config=linear_config,
        optimizer=linear_optimizer,
        steps_per_checkpoint=steps_per_checkpoint,
        total_steps=total_steps,
    )

    exp_optimizer = SGD(module.parameters(), lr=base_lr)
    exp_config = LRSchedulerConfig(warmup_fraction=warmup_fraction, decay="exponential")
    exp_scheduler = LRScheduler(
        config=exp_config, optimizer=exp_optimizer, steps_per_checkpoint=steps_per_checkpoint, total_steps=total_steps
    )

    cosine_optimizer = SGD(module.parameters(), lr=base_lr)
    cosine_config = LRSchedulerConfig(warmup_fraction=warmup_fraction, decay="cosine", t_0=steps_per_checkpoint)
    cosine_scheduler = LRScheduler(
        config=cosine_config,
        optimizer=cosine_optimizer,
        steps_per_checkpoint=steps_per_checkpoint,
        total_steps=total_steps,
    )

    warmup_steps = total_steps * warmup_fraction
    for i in range(total_steps):
        # Offset by 1
        step = i + 1

        const_scheduler.step()
        const_lr = const_optimizer.param_groups[0]["lr"]
        assert const_lr == base_lr, f"step: {step}"

        linear_scheduler.step()
        linear_lr = linear_optimizer.param_groups[0]["lr"]

        exp_scheduler.step()
        exp_lr = exp_optimizer.param_groups[0]["lr"]

        cosine_scheduler.step()
        cosine_lr = cosine_optimizer.param_groups[0]["lr"]

        if step < warmup_steps:
            assert linear_lr == exp_lr, f"step: {step}"
            assert linear_lr == cosine_lr, f"step: {step}"
            assert linear_lr < base_lr, f"step: {step}"
        elif step == warmup_steps:
            assert linear_lr == base_lr, f"step: {step}"
            assert cosine_lr == base_lr, f"step: {step}"
            assert exp_lr == base_lr, f"step: {step}"
        else:
            assert linear_lr < base_lr, f"step: {step}"
            assert exp_lr < base_lr, f"step: {step}"
            assert cosine_lr <= base_lr, f"step: {step}"

    assert linear_lr < exp_lr
    assert exp_lr < cosine_lr
    assert cosine_lr == base_lr


def test_lr_scheduler_reduce_on_plateau():
    total_eval_steps = 100
    base_lr = 1.0
    reduce_limit = 3

    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    output1 = NumberOutputFeature(ECDNumberOutputFeatureConfig(name="output1", input_size=10), output_features={})

    optimizer = SGD(module.parameters(), lr=base_lr)
    config = LRSchedulerConfig(
        warmup_evaluations=0,
        decay=None,
        reduce_on_plateau=reduce_limit,
        reduce_on_plateau_patience=10,
        reduce_on_plateau_rate=0.1,
    )
    scheduler = LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=0, total_steps=0)

    progress_tracker = get_new_progress_tracker(
        batch_size=64,
        best_eval_metric_value=sys.float_info.max,
        best_increase_batch_size_eval_metric=sys.float_info.max,
        learning_rate=base_lr,
        output_features={"output1": output1},
    )

    num_reductions = 0

    last_lr = optimizer.param_groups[0]["lr"]
    steps_to_plateau = 5
    loss = 10.0
    for epoch in range(total_eval_steps):
        for i in range(100):
            # Simulate batch-wise steps. If we make a mistake, then this will reset
            # the learning rate.
            scheduler.step()

        steps_to_plateau -= 1
        if steps_to_plateau > 0:
            loss -= 0.1

        progress_tracker.train_metrics["output1"]["loss"].append(
            TrainerMetric(epoch=epoch, step=epoch * 100, value=loss)
        )
        scheduler.eval_step(progress_tracker, "output1")
        lr = optimizer.param_groups[0]["lr"]
        if lr < last_lr:
            # Reset steps to plateau
            steps_to_plateau = 5
            num_reductions += 1
        last_lr = lr

    assert num_reductions == reduce_limit

    # 3 reductions that multiply by 0.1 each time
    assert np.isclose(lr, 0.001)


def test_lr_scheduler_cosine_decay_fixed_period():
    total_steps = 10000
    steps_per_checkpoint = 1000
    base_lr = 1.0

    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))

    optimizer = SGD(module.parameters(), lr=base_lr)
    config = LRSchedulerConfig(decay="cosine", t_0=steps_per_checkpoint, decay_rate=0, reduce_on_plateau=0)
    scheduler = LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=0, total_steps=0)

    curr_lr = base_lr
    prev_lr = base_lr
    num_restarts = 0
    for step in range(total_steps + 1):
        # Cosine annealing formula
        expected_lr = base_lr * 0.5 * (1 + math.cos(math.pi * (step % steps_per_checkpoint) / steps_per_checkpoint))
        assert np.isclose(curr_lr, expected_lr), f"step: {step}"

        if prev_lr < curr_lr:
            # Since Cosine decay is periodic, we should see the learning rate
            # decrease and then increase again.
            num_restarts += 1

        prev_lr = curr_lr
        scheduler.step()

        curr_lr = optimizer.param_groups[0]["lr"]

    assert num_restarts == 10, f"num_restarts: {num_restarts}"


def test_lr_scheduler_cosine_decay_increasing_period():
    total_steps = 20000
    steps_per_checkpoint = 1000
    base_lr = 1.0

    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))

    optimizer = SGD(module.parameters(), lr=base_lr)
    config = LRSchedulerConfig(
        decay="cosine",
        t_0=steps_per_checkpoint,
        t_mult=2,
        decay_rate=0,
        reduce_on_plateau=0,
    )
    scheduler = LRScheduler(
        config=config, optimizer=optimizer, steps_per_checkpoint=steps_per_checkpoint, total_steps=total_steps
    )

    curr_lr = base_lr
    prev_lr = base_lr
    num_restarts = 0
    for _ in range(total_steps + 1):
        if prev_lr < curr_lr:
            # Since Cosine decay is periodic, we should see the learning rate
            # decrease and then increase again.
            num_restarts += 1

        prev_lr = curr_lr
        scheduler.step()

        curr_lr = optimizer.param_groups[0]["lr"]

    # 1000, 3000, 6000, 12000, 24000 (but we stop at 20000)
    assert num_restarts == 4, f"num_restarts: {num_restarts}"


@pytest.mark.parametrize("decay", ["linear", "polynomial"])
def test_lr_scheduler_decay_after_warmup(decay: str):
    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    base_lr = 1.0
    config = LRSchedulerConfig(warmup_fraction=0.4, decay=decay)
    optimizer = SGD(module.parameters(), lr=base_lr)
    scheduler = LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=10, total_steps=10)

    lrs = []
    for _ in range(10):
        lrs.append(optimizer.param_groups[0]["lr"])
        scheduler.step()
    lrs.append(optimizer.param_groups[0]["lr"])

    # 4 warmup steps, then a straight line from the base learning rate to 0 in the 6 steps which are left. This is what
    # polynomial decay does too with the default power of 1.
    assert lrs == pytest.approx([0, 1 / 4, 2 / 4, 3 / 4, 1, 5 / 6, 4 / 6, 3 / 6, 2 / 6, 1 / 6, 0])


@pytest.mark.parametrize("decay", ["linear", "polynomial"])
@pytest.mark.parametrize(
    "warmup, total_steps, peak_step",
    [
        ({"warmup_fraction": 0.25}, 10, 3),
        ({"warmup_evaluations": 0.5}, 10, 3),
        ({"warmup_fraction": 0.07}, 100, 7),
    ],
)
def test_warmup_and_decay_use_the_same_step_boundary(decay, warmup, total_steps, peak_step):
    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    optimizer = SGD(module.parameters(), lr=1.0)
    config = LRSchedulerConfig(decay=decay, **warmup)
    scheduler = LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=5, total_steps=total_steps)

    lrs = [optimizer.param_groups[0]["lr"]]
    for _ in range(total_steps):
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])

    assert lrs[peak_step - 1] == pytest.approx((peak_step - 1) / peak_step)
    assert lrs[peak_step] == pytest.approx(1.0)
    assert lrs[peak_step + 1] == pytest.approx(1 - 1 / (total_steps - peak_step))
    assert lrs[-1] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "staircase, expected_lrs",
    [
        (False, {0: 1.0, 5: 0.5**0.5, 10: 0.5, 15: 0.5**1.5, 20: 0.25}),
        (True, {0: 1.0, 1: 1.0, 9: 1.0, 10: 0.5, 19: 0.5, 20: 0.25}),
    ],
)
def test_lr_scheduler_exponential_decay_starts_at_the_base_learning_rate(
    staircase: bool, expected_lrs: dict[int, float]
):
    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    optimizer = SGD(module.parameters(), lr=1.0)
    config = LRSchedulerConfig(decay="exponential", decay_rate=0.5, decay_steps=10, staircase=staircase)
    scheduler = LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=10, total_steps=20)

    lrs = [optimizer.param_groups[0]["lr"]]
    for _ in range(20):
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])

    assert {step: lrs[step] for step in expected_lrs} == pytest.approx(expected_lrs)


def test_lr_scheduler_inverse_sqrt_decay_starts_at_the_base_learning_rate():
    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    optimizer = SGD(module.parameters(), lr=1.0)
    config = LRSchedulerConfig(decay="inverse_sqrt", inverse_sqrt_warmup_steps=5)
    scheduler = LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=10, total_steps=20)

    lrs = [optimizer.param_groups[0]["lr"]]
    for _ in range(20):
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])

    # The rate peaks at inverse_sqrt_warmup_steps, and decays as 1/sqrt(step / peak) after it.
    expected_lrs = {0: 1.0, 5: 1.0, 10: math.sqrt(5 / 10), 20: math.sqrt(5 / 20)}
    assert {step: lrs[step] for step in expected_lrs} == pytest.approx(expected_lrs)


def test_lr_scheduler_inverse_sqrt_decay_continues_from_the_warmup_peak():
    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    optimizer = SGD(module.parameters(), lr=1.0)
    config = LRSchedulerConfig(decay="inverse_sqrt", warmup_fraction=0.1, inverse_sqrt_warmup_steps=10)
    scheduler = LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=5, total_steps=100)

    lrs = [optimizer.param_groups[0]["lr"]]
    for _ in range(100):
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])

    # The warmup ends at the base learning rate, and the decay counts the steps of the whole run instead of starting
    # over, so the rate neither drops at the boundary nor stays below the base.
    assert lrs[9] == pytest.approx(0.9)
    assert lrs[10] == pytest.approx(1.0)
    assert lrs[20] == pytest.approx(math.sqrt(10 / 20))
    assert lrs[40] == pytest.approx(0.5)


def test_lr_scheduler_save_load():
    steps_per_checkpoint = 10
    total_steps = 100
    base_lr = 1.0
    reduce_limit = 3

    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    output1 = NumberOutputFeature(ECDNumberOutputFeatureConfig(name="output1", input_size=10), output_features={})

    optimizer = SGD(module.parameters(), lr=base_lr)
    config = LRSchedulerConfig(warmup_fraction=0.2, reduce_on_plateau=reduce_limit)
    scheduler = LRScheduler(
        config=config, optimizer=optimizer, steps_per_checkpoint=steps_per_checkpoint, total_steps=total_steps
    )

    progress_tracker = get_new_progress_tracker(
        batch_size=64,
        best_eval_metric_value=sys.float_info.max,
        best_increase_batch_size_eval_metric=sys.float_info.max,
        learning_rate=base_lr,
        output_features={"output1": output1},
    )

    for _ in range(10):
        scheduler.step()

    progress_tracker.train_metrics["output1"]["loss"].append(TrainerMetric(epoch=0, step=10, value=1.0))
    scheduler.eval_step(progress_tracker, "output1")

    optimizer_state = optimizer.state_dict()
    scheduler_state = scheduler.state_dict()

    optimizer2 = SGD(module.parameters(), lr=base_lr)
    scheduler2 = LRScheduler(
        config=config, optimizer=optimizer2, steps_per_checkpoint=steps_per_checkpoint, total_steps=total_steps
    )

    # Important: state needs to be loaded after init of optimizer and scheduler, otherwise
    # it can override loaded state
    optimizer2.load_state_dict(optimizer_state)
    scheduler2.load_state_dict(scheduler_state)

    lr = optimizer.param_groups[0]["lr"]
    assert lr == optimizer2.param_groups[0]["lr"]
    assert scheduler.state_dict() == scheduler2.state_dict()

    for _ in range(10):
        scheduler.step()
        scheduler2.step()

    progress_tracker.train_metrics["output1"]["loss"].append(TrainerMetric(epoch=1, step=20, value=0.8))
    scheduler.eval_step(progress_tracker, "output1")
    scheduler2.eval_step(progress_tracker, "output1")

    assert lr != optimizer.param_groups[0]["lr"]
    assert optimizer.param_groups[0]["lr"] == optimizer2.param_groups[0]["lr"]
    assert scheduler.state_dict() == scheduler2.state_dict()


def test_lr_scheduler_one_cycle_peaks_at_the_base_learning_rate():
    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    optimizer = SGD(module.parameters(), lr=0.5, momentum=0.9)
    config = LRSchedulerConfig(decay="one_cycle", pct_start=0.5)
    # The trainer creates a first schedule before it knows the number of steps.
    LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=0, total_steps=0)
    scheduler = LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=10, total_steps=100)

    lrs = []
    for _ in range(100):
        lrs.append(optimizer.param_groups[0]["lr"])
        scheduler.step()
    assert max(lrs) == pytest.approx(0.5, rel=0.01)


def test_lr_scheduler_one_cycle_keeps_the_learning_rates_of_parameter_groups():
    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    weights, biases = [], []
    for parameter in module.parameters():
        (weights if parameter.ndim > 1 else biases).append(parameter)
    optimizer = SGD([{"params": weights, "lr": 0.5}, {"params": biases, "lr": 0.1}], momentum=0.9)
    scheduler = LRScheduler(LRSchedulerConfig(decay="one_cycle"), optimizer, steps_per_checkpoint=0, total_steps=0)
    scheduler.set_steps(steps_per_checkpoint=10, total_steps=100)

    lrs = []
    for _ in range(100):
        lrs.append([group["lr"] for group in optimizer.param_groups])
        scheduler.step()
    assert [max(group_lrs) for group_lrs in zip(*lrs)] == pytest.approx([0.5, 0.1], rel=0.01)


def test_lr_scheduler_one_cycle_repairs_the_peak_of_old_checkpoints():
    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    config = LRSchedulerConfig(decay="one_cycle")
    optimizer = SGD(module.parameters(), lr=0.5, momentum=0.9)
    scheduler = LRScheduler(config, optimizer, steps_per_checkpoint=0, total_steps=0)
    old_state = optimizer.state_dict()
    # Before 0.18.16, the peak was the lowest learning rate of a first schedule.
    old_state["param_groups"][0].update(lr=2e-6, initial_lr=8e-8, max_lr=2e-6, min_lr=8e-12)
    optimizer.load_state_dict(old_state)

    scheduler.set_steps(steps_per_checkpoint=10, total_steps=100, completed_steps=30)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.5, rel=0.01)


@pytest.mark.parametrize("interrupted_step", [25, 30], ids=["between_evaluations", "after_reduction"])
@pytest.mark.parametrize("total_steps", [40, 60])
@pytest.mark.parametrize("decay", [*decay_registry, "one_cycle"])
def test_lr_scheduler_continues_when_resuming(decay: str | None, total_steps: int, interrupted_step: int):
    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    config = LRSchedulerConfig(decay=decay, warmup_fraction=0.2, reduce_on_plateau=2, reduce_on_plateau_patience=0)

    def start(num_steps: int, checkpoint: tuple | None = None):
        # As in the trainer, the number of steps is known only after the checkpoint is loaded.
        optimizer = SGD(module.parameters(), lr=0.5, momentum=0.9)
        scheduler = LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=0, total_steps=0)
        completed_steps = 0
        if checkpoint is not None:
            optimizer_state, scheduler_state, completed_steps = checkpoint
            optimizer.load_state_dict(optimizer_state)
            scheduler.load_state_dict(scheduler_state)
        scheduler.set_steps(steps_per_checkpoint=10, total_steps=num_steps, completed_steps=completed_steps)
        return optimizer, scheduler

    progress_tracker = get_new_progress_tracker(
        batch_size=64,
        best_eval_metric_value=sys.float_info.max,
        best_increase_batch_size_eval_metric=sys.float_info.max,
        learning_rate=0.5,
        output_features={"output1": None},
    )

    def train(optimizer, scheduler, first_step: int, last_step: int) -> list[float]:
        lrs = []
        for step in range(first_step, last_step):
            lrs.append(optimizer.param_groups[0]["lr"])
            scheduler.step()
            if (step + 1) % 10 == 0:
                # The loss never improves, so every evaluation after the first one reduces the learning rate.
                progress_tracker.train_metrics["output1"]["loss"].append(TrainerMetric(epoch=0, step=step, value=1.0))
                scheduler.eval_step(progress_tracker, "output1")
        return lrs

    expected = train(*start(total_steps), 0, total_steps)

    # The run that is interrupted may have fewer steps than the one that resumes it.
    optimizer, scheduler = start(40)
    train(optimizer, scheduler, 0, interrupted_step)
    resumed = start(total_steps, checkpoint=(optimizer.state_dict(), scheduler.state_dict(), interrupted_step))
    assert train(*resumed, interrupted_step, total_steps) == pytest.approx(expected[interrupted_step:])


def test_reduce_on_plateau_applies_each_reduction_once():
    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    optimizer = SGD(module.parameters(), lr=1.0)
    config = LRSchedulerConfig(reduce_on_plateau=3, reduce_on_plateau_patience=0, reduce_on_plateau_rate=0.1)
    scheduler = LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=1, total_steps=10)
    progress_tracker = get_new_progress_tracker(
        batch_size=64,
        best_eval_metric_value=sys.float_info.max,
        best_increase_batch_size_eval_metric=sys.float_info.max,
        learning_rate=1.0,
        output_features={"output1": None},
    )

    # The loss never improves, so every evaluation after the first one reduces the learning rate.
    lrs = []
    for step in range(5):
        scheduler.step()
        progress_tracker.train_metrics["output1"]["loss"].append(TrainerMetric(epoch=0, step=step, value=1.0))
        scheduler.eval_step(progress_tracker, "output1")
        lrs.append(optimizer.param_groups[0]["lr"])
    assert lrs == pytest.approx([1.0, 0.1, 0.01, 0.001, 0.001])


def test_continuing_the_schedule_logs_each_reduction_once(caplog):
    module = NumberInputFeature(NumberInputFeatureConfig(name="num1", encoder=DenseEncoderConfig()))
    optimizer = SGD(module.parameters(), lr=1.0)
    config = LRSchedulerConfig(reduce_on_plateau=1, reduce_on_plateau_patience=0)
    scheduler = LRScheduler(config=config, optimizer=optimizer, steps_per_checkpoint=0, total_steps=0)
    state = scheduler.state_dict()
    state["eval_scheduler_state"]["_num_reduce_lr"] = 1
    scheduler.load_state_dict(state)

    with caplog.at_level("INFO", logger="ludwig"):
        scheduler.set_steps(steps_per_checkpoint=10, total_steps=100, completed_steps=50)
    assert len([message for message in caplog.messages if "reducing learning rate" in message]) == 1
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
