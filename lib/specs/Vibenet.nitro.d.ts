import type { HybridObject } from 'react-native-nitro-modules';
export interface PredictionResult {
    acousticness: number;
    danceability: number;
    energy: number;
    instrumentalness: number;
    liveness: number;
    speechiness: number;
    valence: number;
}
export interface Vibenet extends HybridObject<{
    ios: 'swift';
    android: 'kotlin';
}> {
    predict(file_path: string): Promise<PredictionResult>;
}
