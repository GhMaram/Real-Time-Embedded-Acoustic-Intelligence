#ifndef MODEL_HPP
#define MODEL_HPP
#include <gui/model/SimulationEngine.hpp>
class ModelListener;
class Model {
public:
    Model();
    void bind(ModelListener* listener) { modelListener = listener; }
    void tick();
    const acoustic::SimulationEngine& simulation() const { return engine; }
    bool configure(const acoustic::Config& config);
    bool start();
    bool stop();
    void reset();
protected:
    ModelListener* modelListener;
private:
    void notify();
    acoustic::SimulationEngine engine;
    unsigned ticks;
};
#endif
