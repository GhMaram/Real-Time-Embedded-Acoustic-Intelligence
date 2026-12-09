#ifndef MODELLISTENER_HPP
#define MODELLISTENER_HPP
#include <gui/model/Model.hpp>
class ModelListener {
public:
    ModelListener() : model(0) {}
    virtual ~ModelListener() {}
    void bind(Model* m) { model = m; }
    virtual void simulationChanged(const acoustic::SimulationEngine&) {}
protected:
    Model* model;
};
#endif
