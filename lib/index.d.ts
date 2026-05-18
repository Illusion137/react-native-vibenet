import type { PredictionResult } from './specs/Vibenet.nitro';
export type { PredictionResult };
export declare function predict(file_path: string): Promise<PredictionResult>;
