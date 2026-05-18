"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.predict = predict;
const react_native_nitro_modules_1 = require("react-native-nitro-modules");
const vibenet = react_native_nitro_modules_1.NitroModules.createHybridObject('Vibenet');
function predict(file_path) {
    return vibenet.predict(file_path);
}
