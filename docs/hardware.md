# Hardware envelope

The release was built and evaluated on one workstation. The limits matter for
reproduction.

- Host RAM: 30 GB. The full PLE table is 10.56 GB and stays on host/SSD; the
  F16 vision projector is 0.90 GB.
- GPU1: 20 GB, non-display card. This is the large-model card.
- GPU0: display card, about 18 GB usable. Use it only for a second job when
  host RAM allows.
- One large model at a time. A 12-15 GB body plus the 10.56 GB table plus the
  0.90 GB projector is about 24-27 GB; a second large model does not fit in
  30 GB.
- Two large models plus the table want about 37.5 GB working set. 48 GB total
  is the practical minimum; 64 GB is comfortable.
- 16k AIME with three slots: `-c 49152 -np 3`, about 13 GB VRAM on GPU1.
- 32k embedding server: `-c 32768 -np 1`, about 13.7 GB VRAM. It cannot run
  beside a second large model on the 30 GB host.
- MTP bench: `-c 4096 -np 1`, about 13-15 GB VRAM depending on the head.
- The 4-layer slice is a random weight cut (PPL about 318k). It validates
  containers, dequant, and wiring only; it is not a quality proxy.

For the full ternary/Scion work, use a 48-80 GB GPU pod. The local box is
enough for the Facet release, the 30-item screens, and the 150-item vision
set.
