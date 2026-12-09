#ifndef AIMODELSVIEW_HPP
#define AIMODELSVIEW_HPP

#include <gui_generated/aimodels_screen/AIModelsViewBase.hpp>
#include <gui/aimodels_screen/AIModelsPresenter.hpp>

class AIModelsView : public AIModelsViewBase
{
public:
    AIModelsView();
    virtual ~AIModelsView() {}
    virtual void setupScreen();
    virtual void tearDownScreen();
protected:
};

#endif // AIMODELSVIEW_HPP
