# ── Model ────────────────────────────────────────────────────────────────────
BLOCK_SIZE = 32       # context window (keep small for memory)
D_MODEL    = 128      # embedding dim
NUM_HEADS  = 4        # attention heads (head_dim = 32)
NUM_LAYERS = 3        # transformer blocks
DROPOUT    = 0.1

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE          = 32
LEARNING_RATE       = 3e-4
EPOCHS              = 5
MAX_STEPS_PER_EPOCH = 1100   # 1100 steps × 5 epochs = 5500 total
                              # at 4.5 batch/s → ~20 min total
                              # covers ~1.4% of dataset per epoch

# ── Checkpointing ─────────────────────────────────────────────────────────────
CHECKPOINT_PATH = "gpt.pth"
LOG_INTERVAL    = 100
