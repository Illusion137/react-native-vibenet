# react-native-vibenet

React Native NitroModules package that predicts audio features from an audio file. Returns seven musical attribute scores, each in the range [0, 1].

Based on [VibeNet](https://github.com/jaeheonshim/vibenet) by jaeheonshim.

## Features

- iOS: CoreML (on-device, no network required)
- Android: ONNX Runtime
- Async — does not block the JS thread

## Installation

```sh
yarn add react-native-vibenet react-native-nitro-modules
```

### iOS

```sh
cd ios && pod install
```

### Android

No extra steps. The ONNX model is bundled as an Android asset.

## Usage

```ts
import { predict } from 'react-native-vibenet'

const result = await predict('/path/to/audio.mp3')

console.log(result.acousticness)     // 0.0 – 1.0
console.log(result.danceability)     // 0.0 – 1.0
console.log(result.energy)           // 0.0 – 1.0
console.log(result.instrumentalness) // 0.0 – 1.0
console.log(result.liveness)         // 0.0 – 1.0
console.log(result.speechiness)      // 0.0 – 1.0
console.log(result.valence)          // 0.0 – 1.0
```

The `file_path` argument must be an absolute file path that the app has read access to.

## Supported formats

- iOS: any format supported by AVFoundation (mp3, m4a, aac, flac, wav, aiff, …)
- Android: any format supported by MediaCodec (mp3, m4a, aac, flac, ogg, wav, …)

## Model conversion (for contributors)

The CoreML model (`ios/vibenet.mlpackage`) and Android model (`android/src/main/assets/vibenet.onnx`) are already included in this package. If you need to regenerate them:

```sh
pip install vibenet coremltools onnx onnx2torch torch torchvision
python3 scripts/convert_model.py
```

## Credits

- Original model and training: [VibeNet](https://github.com/jaeheonshim/vibenet) by [@jaeheonshim](https://github.com/jaeheonshim)
- Native module bridge: [NitroModules](https://github.com/mrousavy/nitro) by [@mrousavy](https://github.com/mrousavy)
