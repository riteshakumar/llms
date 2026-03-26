# Character-level small run, similar spirit to nanoGPT quickstart.
out_dir = "out-shakespeare-char"
eval_interval = 250
log_interval = 10
eval_iters = 100
always_save_checkpoint = True

batch_size = 64
block_size = 256

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2
bias = False

learning_rate = 1e-3
max_iters = 5000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0

warmup_iters = 100
lr_decay_iters = 5000
min_lr = 1e-4

dataset = "data/shakespeare_char"
device = "cuda"
compile = True
