#include <jni.h>
#include <fbjni/fbjni.h>
#include "NitroVibenetOnLoad.hpp"
#include "JHybridVibenetSpec.hpp"
#include <NitroModules/HybridObjectRegistry.hpp>

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
    return facebook::jni::initialize(vm, []() {
        margelo::nitro::vibenet::registerAllNatives();

        margelo::nitro::HybridObjectRegistry::registerHybridObjectConstructor(
            "Vibenet",
            []() -> std::shared_ptr<margelo::nitro::HybridObject> {
                static const auto java_class =
                    jni::findClassStatic("com/margelo/nitro/vibenet/HybridVibenet");
                static const auto ctor =
                    java_class->getConstructor<jni::JObject()>();

                auto java_instance = java_class->newObject(ctor);
                auto java_part = jni::static_ref_cast<
                    margelo::nitro::vibenet::JHybridVibenetSpec::JavaPart
                >(java_instance);

                return std::make_shared<margelo::nitro::vibenet::JHybridVibenetSpec>(java_part);
            }
        );
    });
}
