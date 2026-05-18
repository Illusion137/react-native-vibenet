import NitroModules
import CoreML

// Label order from vibenet/__init__.py
// labels = ['acousticness', 'danceability', 'energy', 'instrumentalness', 'liveness', 'speechiness', 'valence']
// LIKELIHOODS = {'acousticness', 'liveness', 'instrumentalness'}  -> sigmoid
// CONTINUOUS  = {'speechiness', 'danceability', 'energy', 'valence'} -> clip [0, 1]

private let label_is_likelihood = [true, false, false, true, true, false, false]

public class HybridVibenet: HybridVibenetSpec_base, HybridVibenetSpec_protocol {

    private var model: MLModel?

    public override init() {
        super.init()
        let bundle = Bundle(for: HybridVibenet.self)
        let model_url = bundle.url(forResource: "vibenet", withExtension: "mlpackage")
            ?? Bundle.main.url(forResource: "vibenet", withExtension: "mlpackage")
        if let model_url = model_url {
            let config = MLModelConfiguration()
            config.computeUnits = .all
            self.model = try? MLModel(contentsOf: model_url, configuration: config)
        }
    }

    public func predict(file_path: String) throws -> Promise<PredictionResult> {
        return Promise.async {
            guard let model = self.model else {
                throw NSError(domain: "Vibenet", code: 1, userInfo: [NSLocalizedDescriptionKey: "CoreML model not loaded"])
            }

            let audio = try load_audio(path: file_path)
            let mel = extract_mel(y: audio, sr: 16000)

            let n_mels = mel.count
            let n_frames = mel[0].count

            // Shape: (1, n_mels, n_frames) - the model expects input named "x"
            let shape: [NSNumber] = [1, NSNumber(value: n_mels), NSNumber(value: n_frames)]
            guard let multi_array = try? MLMultiArray(shape: shape, dataType: .float32) else {
                throw NSError(domain: "Vibenet", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to create MLMultiArray"])
            }

            let data_ptr = multi_array.dataPointer.bindMemory(to: Float.self, capacity: n_mels * n_frames)
            for m in 0..<n_mels {
                for t in 0..<n_frames {
                    data_ptr[m * n_frames + t] = mel[m][t]
                }
            }

            let input = try MLDictionaryFeatureProvider(dictionary: ["x": multi_array])
            let output = try model.prediction(from: input)

            guard let logits_array = output.featureValue(for: "var_1841")?.multiArrayValue else {
                throw NSError(domain: "Vibenet", code: 3, userInfo: [NSLocalizedDescriptionKey: "Missing model output"])
            }

            let logits = (0..<7).map { Float(truncating: logits_array[$0]) }

            return PredictionResult(
                acousticness: Double(apply_activation(logits[0], is_likelihood: label_is_likelihood[0])),
                danceability: Double(apply_activation(logits[1], is_likelihood: label_is_likelihood[1])),
                energy: Double(apply_activation(logits[2], is_likelihood: label_is_likelihood[2])),
                instrumentalness: Double(apply_activation(logits[3], is_likelihood: label_is_likelihood[3])),
                liveness: Double(apply_activation(logits[4], is_likelihood: label_is_likelihood[4])),
                speechiness: Double(apply_activation(logits[5], is_likelihood: label_is_likelihood[5])),
                valence: Double(apply_activation(logits[6], is_likelihood: label_is_likelihood[6]))
            )
        }
    }
}

private func apply_activation(_ logit: Float, is_likelihood: Bool) -> Float {
    if is_likelihood {
        return 1.0 / (1.0 + exp(-logit))
    } else {
        return min(1.0, max(0.0, logit))
    }
}
