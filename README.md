# cuda_h2d_ring
inprogress: expanding on my spsc using cuda and a cloud h100 gpu to pin a shared memory block on host RAM. sending item batches over a h2d ring buffer with zero copy over pcie
![CPU to GPU lock-free ring buffer](docs/design_helper.png)
