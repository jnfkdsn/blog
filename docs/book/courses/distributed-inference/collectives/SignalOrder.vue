<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const thread = ref(76)
const block = computed(() => Math.floor(thread.value/512))
const linked = computed(() => block.value===0)
</script>
<template>
  <figure class="di" data-demo="SignalOrder">
<div class="choose" role="group" aria-label="选择 GPU 1 上读取临时值的线程">
      <button v-for="i in [76,77,588]" :key="i" :aria-pressed="thread===i" @click="thread=i">线程 {{i}}</button>
    </div>
    <div class="timing">
      <b>GPU 0 · 写端</b><b>GPU 1 · 读端</b>
      <div class="cell" :class="{gap:!linked}">块 0 · 线程 76<br>写偏移 18,508</div>
      <div class="tip">{{linked?'沿这个值的发布顺序往下读':'块 0 可能尚未写完'}}</div>
      <div class="down" :class="{bad:!linked}">{{linked?'↓':'× 不同块'}}</div><span></span>
      <div class="cell">块 {{block}}<br>写后块内会合</div><span></span>
      <div class="down">↓</div><span></span>
      <div class="cell signal">块 {{block}} · 局部 1<br>release 写</div>
      <div class="cell signal">块 {{block}} · 局部 0<br>acquire 读到</div>
      <div class="wire">→　GPU 1 的 end[{{block}}][0]　→</div>
      <span></span><div class="down">↓</div>
      <span></span><div class="cell">块 {{block}}<br>读前块内会合</div>
      <span></span><div class="down">↓</div>
      <div class="tip">始终读取<br>GPU 0 的临时区</div>
      <div class="cell" :class="{gap:!linked}">块 {{block}} · 线程 {{thread}}<br>读偏移 18,508</div>
    </div>
    <div class="readout" aria-live="polite">{{!linked?
      '块 1 收到了块 1 的信号。即使地址正确，块 0 的写入也可能还没发生。':
      thread===76?'原实现中两端都在块 0。写入经过两次块内会合和一次跨卡通知，先于读取。':
      '线程 77 仍在块 0，经过同一个会合点。就这一条依赖而言，换线程仍能保证可见。'}}</div>
    <figcaption>只画 GPU 0 到 GPU 1 的一条通知。局部 1 和局部 0 表示块内线程号。竖向箭头表示先后，横向箭头表示本轮信号的传递。</figcaption>
  </figure>
</template>
<style scoped>

.timing{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:12px;text-align:center;align-items:center;line-height:1.55}
.timing b{margin-bottom:8px}
.cell{border-radius:8px;border:1px solid var(--line);padding:6px 2px;background:var(--vp-c-bg)}
.down{font-size:1.07em;line-height:1.3;color:var(--accent)}
.timing .bad,.gap{color:var(--warm);border-color:var(--warm);border-style:dashed}
.timing .bad{border:none}
.signal,.wire{color:var(--accent);border-color:var(--accent);background:var(--tint)}
.wire{grid-column:1/-1;justify-self:center;padding:1px 12px;border-radius:6px;margin-top:4px}
.tip{font-size:.9em;color:var(--vp-c-text-2)}
@container (max-width:305px){.timing{column-gap:6px;font-size:13px}}

</style>
