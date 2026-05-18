package com.margelo.nitro.vibenet

import android.content.Context
import com.facebook.react.bridge.NativeModule
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.module.model.ReactModuleInfoProvider
import com.facebook.react.BaseReactPackage

class NitroVibenetPackage : BaseReactPackage() {
    override fun getModule(name: String, reactContext: ReactApplicationContext): NativeModule? = null

    override fun getReactModuleInfoProvider(): ReactModuleInfoProvider = ReactModuleInfoProvider { HashMap() }

    override fun createNativeModules(reactContext: ReactApplicationContext): List<NativeModule> {
        HybridVibenet.app_context = reactContext.applicationContext
        return emptyList()
    }

    companion object {
        init {
            NitroVibenetOnLoad.initializeNative()
        }
    }
}
