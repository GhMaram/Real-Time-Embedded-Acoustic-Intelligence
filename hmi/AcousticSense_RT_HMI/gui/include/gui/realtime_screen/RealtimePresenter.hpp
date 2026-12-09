#ifndef REALTIMEPRESENTER_HPP
#define REALTIMEPRESENTER_HPP

#include <gui/model/ModelListener.hpp>
#include <mvp/Presenter.hpp>

using namespace touchgfx;

class RealtimeView;

class RealtimePresenter : public touchgfx::Presenter, public ModelListener
{
public:
    RealtimePresenter(RealtimeView& v);

    /**
     * The activate function is called automatically when this screen is "switched in"
     * (ie. made active). Initialization logic can be placed here.
     */
    virtual void activate();

    /**
     * The deactivate function is called automatically when this screen is "switched out"
     * (ie. made inactive). Teardown functionality can be placed here.
     */
    virtual void deactivate();

    void refresh();
    void simulationChanged(const acoustic::SimulationEngine& engine) override;
    virtual ~RealtimePresenter() {}

private:
    RealtimePresenter();

    RealtimeView& view;
};

#endif // REALTIMEPRESENTER_HPP
