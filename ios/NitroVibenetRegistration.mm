#include "NitroVibenet-Swift-Cxx-Umbrella.hpp"
#include "HybridVibenetSpecSwift.hpp"
#include <NitroModules/HybridObjectRegistry.hpp>

__attribute__((constructor))
static void register_nitro_vibenet() {
    margelo::nitro::HybridObjectRegistry::registerHybridObjectConstructor(
        "Vibenet",
        []() -> std::shared_ptr<margelo::nitro::HybridObject> {
            auto swift_instance = NitroVibenet::HybridVibenet::init();
            return swift_instance.getCxxWrapper().getCxxPart();
        }
    );
}
