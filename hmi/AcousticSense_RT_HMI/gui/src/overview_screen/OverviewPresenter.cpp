#include <gui/overview_screen/OverviewView.hpp>
#include <gui/overview_screen/OverviewPresenter.hpp>

OverviewPresenter::OverviewPresenter(OverviewView& v)
    : view(v)
{

}

void OverviewPresenter::activate()
{

}

void OverviewPresenter::deactivate()
{

}

void OverviewPresenter::refresh()
{
    if (model) view.updateSimulation(model->simulation());
}

void OverviewPresenter::simulationChanged(const acoustic::SimulationEngine& engine)
{
    view.updateSimulation(engine);
}
