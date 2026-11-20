# Changelog

- Added P4/P8 RTL with packed output-channel weights, pipelined signed split MACs, tail-aware writes, explicit activation RAM pages and per-eye cycle counters.
- Added a two-credit CRC-protected UART stream with capability exchange, strict sample ordering, timestamps and compact replies. Preserved the legacy command top and board pinout.
- Added common webcam/video/ROI execution modes, OpenCV native batches, a ROM-backed exact reference and bounded capture-time ocular monitoring.
- Added a matching-input benchmark, labeled metric path, raw records, report and plotting tools, plus isolated Windows ISE/programming commands.
- Added independent integer goldens, self-checking P4/P8 RTL and full-bit-rate P4 serial regressions, software protocol tests and physical replay acceptance.
- Replaced the CRC host loop with the equivalent native standard-library CRC, expanded legacy simulator discovery, and retained prior tests and measurements.
