# Limitations

- P4 now has ISE 14.7 synthesis, routed 20 ns timing, ROM/arithmetic and physical programming evidence on the connected AX309. P8 has arithmetic simulation evidence only and remains experimental; no P8 build or physical performance claim is made.
- The 1 Mbaud UART limits complete-frame throughput. Native CPU inference can remain faster. The observed historical laptop result is preserved in `RESULTS`.
- The firmware uses one image workspace and two credited host eyes. Cross-sample execution is sequential. Thread-level camera overlap and wire/kernel overlap do not increase the UART's bit rate.
- The hardware board reports a 32-bit compatibility fingerprint. The asset and build manifests carry full digests. The UART is designed for a local cable.
- A damaged or interrupted session is discarded at the host. Use a new HELLO after the line has gone idle. The application exits with an unavailable state, so it does not publish retry results from an uncertain sample.
- Frame age on camera uses the host timestamp returned after capture read, rather than a sensor-internal timestamp. Offline replay uses encoded media timestamps or the declared ROI timestamps. Codec timestamp errors are explicit.
- Eye-state metrics use independently labeled data supplied by the owner. The bundled fixture is synthetic. The ocular indicator is an educational, configurable heuristic. Closed-eye fraction is derived from predicted discrete eye states, excluding unavailable intervals. It is not calibrated PERCLOS80 or validated fatigue diagnosis.
- Google Face Landmarker is a separate version-pinned download for camera/video. The bundled model and ROI fixture cover fully local offline replay after standard Python dependencies are installed.
