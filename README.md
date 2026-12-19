# NeoCam: a burst-merge camera for the Moto Edge 50 Neo

NeoCam is a Camera2 + OpenCV camera app built around the Edge 50 Neo's three rear lenses:

| Button | Hardware | How it's opened |
|---|---|---|
| 0.5× | 13 MP ultrawide (13 mm eq, AF) | its own camera ID if Motorola exposes it, else the phone's zoom switching |
| 1× | 50 MP Sony LYT-700C main, OIS (12.5 MP binned output) | camera 0 |
| 2× | main, centre crop | zoom ratio 2.0 |
| 3× | 10 MP telephoto, OIS (73 mm eq) | own ID, or zoom ratio 3.0 so the HAL switches to the tele |
| Macro | ultrawide at close focus | AF macro mode on the ultrawide |
| Selfie | 32 MP front | front camera ID |

## What makes the photos better than the stock app

Each shutter press runs an HDR+-style pipeline:

1. **Burst capture.** Photo mode takes 8 frames at about −0.7 EV to protect highlights. Night mode takes 6–12 longer frames (up to 1/8 s with OIS) at lower ISO. The ISP's noise reduction and sharpening are turned down so the merge sees real detail.
2. **Reference + alignment.** The sharpest of the first 3 frames becomes the reference. Every other frame is aligned to it with phase correlation, then ECC (shift + rotation) on quarter-res luma.
3. **Robust merge.** Frames are averaged per pixel in YUV. Any pixel whose luma or colour differs from the reference beyond the noise level is rejected, so moving people and cars don't ghost.
4. **Tone mapping.** The image is linearised, the exposure gain is applied, highlights roll off (Reinhard), and it's re-gamma'd. The result has lifted shadows and unclipped skies.
5. **Finish.** Light CLAHE local contrast, a measured unsharp mask (no Moto-style oversharpening), chroma noise smoothing and natural saturation.

On a synthetic 8-frame ISO 800 test, the merge gained about +8.7 dB PSNR over a single frame, with no ghost from a moving object.

Other features: tap to focus/expose, RAW (DNG) toggle, volume keys as shutter, and EXIF data. Photos go to `DCIM/NeoCam`.

**Lens info** (top left) lists every camera the phone exposes, including hidden ones, and which physical lens is live. If a lens shows as "via phone zoom" or "digital", copy that screen and share it so the app can be tuned.

## Build it

### Option A: Android Studio (laptop)
1. Unzip, then **File → Open** the `NeoCam` folder and let Gradle sync. It downloads the SDK 35 platform and OpenCV 4.10.0.
2. On the phone, turn on Developer options → USB debugging, and connect it.
3. Press **Run**. Or use **Build → Build APK(s)** and copy `app/build/outputs/apk/…` to the phone.

### Option B: GitHub Actions (no laptop needed after upload)
1. Create a GitHub repo and push this folder (the `.github/workflows/build.yml` file must be included).
2. Open the repo's **Actions** tab. The "Build NeoCam APK" run builds `app-release.apk` (signed with a debug key so it installs directly).
3. Download the `NeoCam-apk` artifact on the phone, unzip it, and install the APK. Allow "install unknown apps" for your browser or file manager.

Requirements: JDK 17, Android Gradle Plugin 8.7.3, Kotlin 2.0.21, minSdk 29, target 35, arm64 only.

## Known limits
- Pixel/iPhone results also depend on years of ML tuning (semantic tone maps, learned denoisers, super-res zoom). This is the classical core of that pipeline, not a clone.
- If Motorola blocks third-party access to the ultrawide or telephoto, those buttons fall back to zoom switching or a digital crop. The note under the viewfinder says which is active.
- Processing a 12.5 MP 8-frame burst takes a few seconds on the Dimensity 7300. The shutter unlocks when the photo is saved.
