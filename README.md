# Spartan-6 eye-based fatigue monitor

The laptop captures video and extracts both eye crops. The ALINX AX309 runs the eye-state CNN for both eyes. The laptop sends the crops through the Xilinx programmer over JTAG, matches the replies by frame, and displays the eye states and fatigue result.

[Release builds](https://github.com/TheLouisMahdi/spartan6-cnn-accelerator/releases/latest) · [Technical architecture](docs/ARCHITECTURE.md) · [Sources and datasheets](docs/SOURCES.md)

## Live operation

The AX309's Mini-USB connection provides power and the optional UART link. A Xilinx Platform Cable USB connects the JTAG header to the laptop. XSDB uses that cable to program the JTAG bitstream and transfer eye data through the Spartan-6 USER1 scan register. [AX309 board manual](https://www.alinx.com/public/upload/file/AX309_User_Manual.pdf) · [Spartan-6 configuration guide](https://docs.amd.com/api/khub/documents/~cZEJpQs2FyMldtiTCZfOQ/content)

The first-time setup installs the Windows Python 3.11 camera dependencies. The released JTAG archive contains a timing-checked bitstream, SVF, and implementation reports. PowerShell extracts the archive and programs the board through XSDB.

```powershell
.\scripts\Setup-Windows.ps1 -CameraAssets
Expand-Archive .\ax309-p8-jtag-v1.0.0.zip .\RESULTS\release-jtag
.\scripts\Program-FPGA.ps1 -BuildDirectory .\RESULTS\release-jtag
```

The source build uses Xilinx ISE 14.7 and runs with `.\scripts\Build-FPGA.ps1 -Lanes 8 -Transport jtag -Output .\RESULTS\build-p8-jtag`.

The following command opens both windows with JTAG transport. F toggles full screen. Q, Esc, or the window's close button ends the session. A standby session must release the board and camera before the live monitor starts.

```powershell
.\scripts\Start-Webcam.ps1 -Backend fpga -Transport jtag -Baseline -DevTools
```

**T** toggles the resizable **Developer Tools** window. Its live trace shows capture, both eye uploads, their replies, and the join. The live chart compares CNN cycle time with the complete host request time across the last 12 seconds. The benchmark chart compares two eyes per request on identical inputs. Both windows use Geist. [Geist font license](assets/fonts/Geist-OFL.txt)

The AX309 buttons and keyboard shortcuts **1–4** select the live mode. XSDB reads the physical button pins with JTAG SAMPLE. The same bitstream serves every mode.

| Key | Live operation |
| --- | --- |
| 1 | The laptop CPU classifies the left eye and the FPGA classifies the right eye. The fatigue panel combines both replies. |
| 2 | The CPU and FPGA each classify the same two crops. Developer Tools compares per-frame CNN times and the preview shows both processors' decisions. |
| 3 | The FPGA classifies both eyes. The monitor shows milliseconds from camera-frame receipt to the fatigue decision. Developer Tools shows the Cortex-A7 reference beside the measured JTAG result. |
| 4 | The FPGA classifies both eyes. The app releases its laptop eye CNN. The laptop still handles camera capture, crop preparation, and fatigue aggregation. |

The live plots start a fresh series at each mode change. The recorded benchmark retains the MicroBlaze reference. The Cortex-A7 reference runs the same fixed-point C on one emulated ARMv7-A core and matches all eight FPGA scores. Its **2.721 ms per pair** is a lower bound at 800 MHz assuming at most two instruction slots per cycle. Timing on physical Cortex-A7 silicon would require a separate measurement. The JTAG board result retains its measured **37.731 ms per pair**. [Cortex-A7 record](docs/thesis/cortex-a7.json) · [Arm Cortex-A7 manual](https://documentation-service.arm.com/static/5e8f089d88295d1e18d3b906) · [NXP 800 MHz Cortex-A7](https://www.nxp.com/products/processors-and-microcontrollers/arm-processors/i-mx-applications-processors/i-mx-7-processors%3AIMX7-SERIES)

`-Mode 3` opens the monitor in the Cortex-A7 view. The following command reproduces the Cortex-A7 record with Vitis ARM GCC and the pinned Unicorn runtime.

```powershell
.\RESULTS\runtime\Scripts\python.exe -m pip install --require-hashes -r PC/requirements-arm.txt
.\RESULTS\runtime\Scripts\python.exe tools/benchmark_a7.py
```

The `source` field in [config/camera.json](config/camera.json) selects the camera. The default `0` selects the first Windows camera. The Git-ignored `config/camera.local.json` takes precedence and can contain an HTTP, HTTPS, or RTSP stream from a phone. The value must be the phone application's direct video URL. Changes take effect when the monitor restarts. [OpenCV video sources](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)

```json
{"source": "http://192.168.1.23:8080/video"}
```

## Data flow

```mermaid
flowchart LR
    Camera["Laptop webcam or phone stream"] --> Host["Laptop CPU<br/>Face landmarks and 32 x 32 BGR eye crops"]
    Host -->|"Two eye crops + frame ID<br/>XSDB / JTAG"| FPGA["Spartan-6 P8<br/>Both eye-state classifications"]
    FPGA -->|"Two scores per eye + frame ID<br/>JTAG replies"| Join["Laptop<br/>Match both results by frame ID"]
    Join --> History["Binocular closure and blink history"]
    History --> Display["Live monitor<br/>Eye states and fatigue indicator"]
```

The live host takes square eye crops before resizing them to the CNN input, preserving eyelid shape. P8 uses fixed-point arithmetic and returns open and closed scores for each crop. Temporal aggregation and display run on the host. [OpenVINO reference eye crop](https://github.com/openvinotoolkit/open_model_zoo/blob/2c9b5c563ab3a202d085a42e2bbfc48f77961f4b/demos/gaze_estimation_demo/cpp/src/eye_state_estimator.cpp) · [P8 RTL](FPGA/rtl/stream_cnn.v)

The live host can correct an open CNN result when both the eyelid geometry and the MediaPipe blink coefficient support closure for that eye. The preview labels a corrected result. An eye stays unavailable when its CNN result is missing or stale. Binocular closure requires two available eyes. [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) · [Eye aspect ratio research](https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-CVWW-2016.pdf)

### What the monitor shows

The exhibition panel shows **Fatigued** or **Not fatigued** once it has usable eye observations. Three continuous seconds with both eyes closed can trigger the alert. Repeated closures require four seconds of elevated closure time in the trailing 15-second window. After an alert, eight seconds below a lower threshold are required to clear it. The thresholds in the configuration apply after a restart. [Live fatigue settings](config/fatigue.json)

**PERCLOS P80** reports the share of observed time when both eyes are at least 80% closed. **Fatigue trend** starts from EYEMEAN, the mean depth of closure, and applies capture-time exponential smoothing. It can rise by at most one percentage point per second and fall by at most half a point per second. Both measures use a trailing 60 seconds of calibrated eyelid observations and require at least 70% valid coverage. Near-full closure bouts shorter than 400 ms are excluded from the closure totals. [Dinges et al., PERCLOS validation](https://rosap.ntl.bts.gov/view/dot/2518) · [400 ms blink exclusion](https://pmc.ncbi.nlm.nih.gov/articles/PMC3274333/) · [NHTSA definitions](https://www.nhtsa.gov/sites/nhtsa.dot.gov/files/811117.pdf) · [NIST EWMA guidance](https://www.itl.nist.gov/div898/handbook/mpc/section2/mpc2211.htm)

## Where the FPGA fits

| Term | Role |
| --- | --- |
| **NPU** | A neural processing unit is hardware specialized for neural-network operations. It may be integrated into a host chip or supplied as a separate accelerator and typically runs a supported set of model operators. [Intel AI hardware guide](https://www.intel.com/content/www/us/en/learn/ai-hardware.html) |
| **DPU in AMD Vitis AI** | A deep-learning processor unit is a configurable inference engine. The Vitis AI compiler maps compatible models to its tensor instruction set. [AMD Vitis AI DPU guide](https://docs.amd.com/r/2.0-English/ug1414-vitis-ai/Deep-Learning-Processor-Unit) |
| **DPU in networking** | A data processing unit offloads infrastructure tasks such as networking, storage, and security. [NVIDIA BlueField overview](https://www.nvidia.com/en-us/networking/products/data-processing-unit/) |
| **Spartan-6 FPGA in this project** | The FPGA is the reconfigurable fabric. The P8 bitstream implements a purpose-built fixed-point accelerator for the eye-state CNN, with up to eight output channels processed in parallel. The RTL and weight ROMs define the supported network. [P8 RTL](FPGA/rtl/stream_cnn.v) |

## Reproduction and repository layout

The physical AX309 and the MicroBlaze XMD baseline used the same fixed-point inputs and a 50 MHz processing clock. Each FPGA transport matched the CPU on 20 single-eye requests and 20 paired requests. JTAG ran at 12 MHz TCK. Board times include the host round trip. The paired results average the slowest of five requests for each of the four fixed pairs. [UART record](docs/thesis/board.json) · [JTAG record](docs/thesis/board-jtag.json)

| Path for both eyes | Time per pair |
| --- | ---: |
| MicroBlaze XMD instruction floor | 564.700 ms |
| Physical AX309 over UART | 72.249 ms |
| Physical AX309 over JTAG | **37.731 ms** |

JTAG was **1.91× faster than UART** and **14.97× faster than the MicroBlaze instruction floor** for these paired requests. The earlier **8.25×** result uses RTL pin timing for one eye. `py -3.11 demo.py` reproduces that simulation. The physical benchmark requires exclusive access to the cable. [RTL reference](docs/thesis/embedded.json) · [MicroBlaze pipeline reference](https://docs.amd.com/api/khub/documents/a3F8VhqERbOzU8MqcGlAdQ/content)

```powershell
.\RESULTS\runtime\Scripts\python.exe tools/benchmark_board.py --transport jtag --output RESULTS/board-jtag.json
```

| Directory | Contents |
| --- | --- |
| [FPGA](FPGA/) | Verilog, model ROMs, board constraints, and programming sources |
| [PC](PC/) | Camera, host inference, UART, eye-state metrics, and embedded CPU reference |
| [scripts](scripts/) and [tools](tools/) | Windows setup, build, programming, live monitor, and simulation commands |
| [tests](tests/) | Python checks, Verilog testbenches, and reference fixtures |
| [docs](docs/) | Technical architecture, sources, and benchmark records |
| [assets](assets/) and [licenses](licenses/) | Model and indicator definitions, plus license notices |
