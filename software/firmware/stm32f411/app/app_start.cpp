// Target entry: main.c calls app_start() once the peripherals are initialised.
#include "app.h"
#include "main.h"

#ifndef YUHOU_TEST_HOOKS
#define YUHOU_TEST_HOOKS 0
#endif

extern "C" void app_start(void) {
  yuhou::app::create_tasks(YUHOU_TEST_HOOKS != 0);
  vTaskStartScheduler();   // never returns: all task memory is static, so it cannot fail for lack of heap
  Error_Handler();
}
