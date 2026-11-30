#ifndef KM_TRACE_H
#define KM_TRACE_H

#include <stdint.h>

/* 本文件由 main/CMakeLists.txt 用 -include 强制包含进 FreeRTOS 组件（仅 C 源），
 * 因此这里的宏先于 FreeRTOS.h 生效，FreeRTOS.h 的 #ifndef 默认实现会被跳过。
 * 目的：统计上下文切换次数，不改内核源码。 */
void km_trace_switch_in(void);
void km_trace_switch_out(void);
uint32_t km_trace_switches_in(void);
uint32_t km_trace_switches_out(void);

#define traceTASK_SWITCHED_IN()   km_trace_switch_in()
#define traceTASK_SWITCHED_OUT()  km_trace_switch_out()

#endif