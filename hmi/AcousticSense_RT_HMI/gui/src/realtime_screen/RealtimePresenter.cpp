#include <gui/realtime_screen/RealtimeView.hpp>
#include <gui/realtime_screen/RealtimePresenter.hpp>

RealtimePresenter::RealtimePresenter(RealtimeView& v)
    : view(v)
{

}

void RealtimePresenter::activate()
{

}

void RealtimePresenter::deactivate()
{

}

void RealtimePresenter::refresh()
{
    if (model) view.updateSimulation(model->simulation());
}

void RealtimePresenter::simulationChanged(const acoustic::SimulationEngine& engine)
{
    view.updateSimulation(engine);
}
