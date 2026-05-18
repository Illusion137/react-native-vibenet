import { NitroModules } from 'react-native-nitro-modules'
import type { Vibenet, PredictionResult } from './specs/Vibenet.nitro'

export type { PredictionResult }

const vibenet = NitroModules.createHybridObject<Vibenet>('Vibenet')

export function predict(file_path: string): Promise<PredictionResult> {
    return vibenet.predict(file_path)
}
