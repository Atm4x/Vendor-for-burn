# OmniVoice TTS worker

The host supplies absolute artifact paths from `install-plan.json`. The plan pins the revision, size and SHA-256 of each downloaded file.
Transport uses UTF-8 JSON lines with `version: 1` and a UUID `id`. Commands are `capabilities`, `load`, `warmup`, `status`, `infer`, `unload` and `shutdown`.
Launch with `--ipc-stdio`, `--model-id` and `--backend cpu|cuda|wgpu`.

GPU backends accept optional `--gpu-id pci:0000:01:00.0` or `--gpu-id luid:7856341201000000`. The shared resolver rejects missing, ambiguous, invalid or CPU selectors at startup. `status.gpu_id` reports the canonical requested selector, or null for the historical default. Changing the device requires a new process.

Pass `--checkpoint`, `--config`, `--tokenizer`, `--codec-checkpoint`, `--codec-config`, `--input-dir` and `--output-dir`.
Send `tts_version: 1`, `text`, `reference_text`, `steps`, `seed`, optional `language` and a `reference` WAV snapshot.
The result includes a 24 kHz PCM16 WAV snapshot. This adapter implements reference-based voice cloning.

Send the launch model ID as **model_id** in the **load** payload. Successful lifecycle replies include **loaded: true** and **warm: true**, respectively.
