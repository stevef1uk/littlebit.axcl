from pathlib import Path

source = Path(
    "training/train_up_proj_14b_real.py"
).read_text()

for mode, input_key in (
    ("conventional", "teacher_hidden"),
    ("compensating", "student_hidden"),
):

    text = source

    prefix = f"down_proj_14b_{mode}"

    text = text.replace(
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight"
    )

    text = text.replace(
        "up_proj_14b_real",
        prefix
    )

    text = text.replace(
        "=== LITTLEBIT-2 14B REAL ACTIVATION QAT ===",
        f"=== DOWN PROJECTION {mode.upper()} QAT ==="
    )

    # Replace activation loading.
    start_marker = "# Genuine pretrained coding activations"

    end_marker = "train_rng = torch.Generator(device=DEVICE)"

    assert text.count(start_marker) == 1
    assert text.count(end_marker) == 1

    start = text.index(start_marker)
    end = text.index(end_marker)

    data_block = f'''
# Aligned teacher and hardware-simulated activations.
DATA = Path(
    "/workspace/training/activations/swiglu_joint_v1"
)

MODE = "{mode}"

train_data = torch.load(
    DATA / "train.pt",
    map_location="cpu",
    weights_only=True
)

x_train = train_data["{input_key}"].to(DEVICE)

y_train = train_data["teacher_output"].to(DEVICE)

del train_data

val_data = torch.load(
    DATA / "validation.pt",
    map_location="cpu",
    weights_only=True
)

# Both experiments use identical deployment validation.
x_val = val_data["student_hidden"].to(DEVICE)

x_val_teacher = val_data["teacher_hidden"].to(DEVICE)

y_val = val_data["teacher_output"].to(DEVICE)

del val_data

assert (b, a) == (5120, 13824)

assert x_train.shape == (32768, 13824)
assert y_train.shape == (32768, 5120)

assert x_val.shape == (4096, 13824)
assert x_val_teacher.shape == (4096, 13824)
assert y_val.shape == (4096, 5120)

for tensor in (
    x_train, y_train, x_val,
    x_val_teacher, y_val
):
    assert torch.isfinite(tensor).all()

print("Training mode:", MODE)
print("Training input:", "{input_key}")
print("Training activations:", tuple(x_train.shape))
print("Training targets:", tuple(y_train.shape))
print("Validation activations:", tuple(x_val.shape))

'''

    text = text[:start] + data_block + text[end:]

    # Replace validation function.
    start = text.index(
        "@torch.no_grad()\ndef validate(step):"
    )

    end = text.index(
        "def save_checkpoint(filename, step):"
    )

    validation_block = '''
@torch.no_grad()
def evaluate_inputs(inputs):

    squared_error = 0.0
    teacher_energy = 0.0
    cosine_sum = 0.0
    count = 0

    for offset in range(0, len(inputs), BATCH_SIZE):

        xb = inputs[offset:offset+BATCH_SIZE]

        target = y_val[offset:offset+BATCH_SIZE]

        pred = student(xb).float()

        assert torch.isfinite(pred).all()

        diff = pred - target

        squared_error += diff.square().sum().item()

        teacher_energy += target.square().sum().item()

        cosine_sum += F.cosine_similarity(
            pred, target, dim=-1
        ).sum().item()

        count += len(xb)

    return {
        "relative_error":
            (squared_error / teacher_energy) ** 0.5,

        "normalized_mse":
            squared_error / teacher_energy,

        "cosine":
            cosine_sum / count,

        "rmse":
            (squared_error / (count * b)) ** 0.5
    }


@torch.no_grad()
def validate(step):

    student.eval()

    deployed = evaluate_inputs(x_val)

    teacher_input = evaluate_inputs(x_val_teacher)

    result = {
        "step": step,
        **deployed,
        "teacher_input_error":
            teacher_input["relative_error"],

        "teacher_input_cosine":
            teacher_input["cosine"],

        "peak_vram_mib":
            torch.cuda.max_memory_allocated() / 2**20
    }

    print(
        f"VALIDATION step={step:4d} "
        f"deployed_error={result['relative_error']:.6f} "
        f"teacher_input_error={result['teacher_input_error']:.6f} "
        f"cosine={result['cosine']:.6f} "
        f"VRAM={result['peak_vram_mib']:.1f} MiB",
        flush=True
    )

    student.train()

    return result


'''

    text = text[:start] + validation_block + text[end:]

    # Use aligned precomputed teacher targets.
    old = (
        "    with torch.no_grad():\n"
        "        target = x @ W.T"
    )

    new = "    target = y_train[indices]"

    assert text.count(old) == 1

    text = text.replace(old, new)

    # Record the experiment configuration.
    old = '        "projection": key,'

    new = (
        '        "projection": key,\n'
        '        "training_mode": MODE,\n'
        '        "activation_dataset": "swiglu_joint_v1",'
    )

    assert text.count(old) == 1

    text = text.replace(old, new)

    assert "up_proj_14b_real" not in text
    assert "target = x @ W.T" not in text

    target = Path(
        f"training/train_down_proj_14b_{mode}.py"
    )

    compile(text, str(target), "exec")

    target.write_text(text)

    print("Created:", target)

print("BOTH DOWN TRAINING SCRIPTS GENERATED")
