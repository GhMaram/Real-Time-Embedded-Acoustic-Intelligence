#include <gui/model/Model.hpp>
#include <gui/model/ModelListener.hpp>

Model::Model() : modelListener(0), ticks(0) {}

void Model::notify() {
    if (modelListener) modelListener->simulationChanged(engine);
}

void Model::tick() {
    // TouchGFX PC simulator default: 60 ticks per simulated second.
    // This is simulated time, not a hardware or wall-clock timing measurement.
    if (engine.state() != acoustic::State::Running) return;
    if (++ticks >= 60u) {
        ticks = 0;
        if (engine.advance(acoustic::SimulationEngine::PeriodMs)) notify();
    }
}

bool Model::configure(const acoustic::Config& config) {
    if (!engine.configure(config)) return false;
    ticks = 0;
    notify();
    return true;
}
bool Model::start() {
    if (!engine.start()) return false;
    ticks = 0;
    notify();
    return true;
}
bool Model::stop() {
    if (!engine.stop()) return false;
    ticks = 0;
    notify();
    return true;
}
void Model::reset() {
    engine.reset();
    ticks = 0;
    notify();
}
