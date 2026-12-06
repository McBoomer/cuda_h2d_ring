# `inprogress: cuda_h2d_ring`

the persistent kernel loops millions of times sending a heartbeat every 1024 empty polls as a liveness stat for the host so the host knows the device is not hung when idle.

inprogress: expanding on my spsc using cuda and a cloud h100 gpu to pin a shared memory block on host RAM. sending item batches over a h2d ring buffer with zero copy over pcie
![CPU to GPU lock-free ring buffer](docs/design_helper.png)
