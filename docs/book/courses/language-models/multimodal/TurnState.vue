<script setup>
import {ref} from 'vue'
const refresh=ref(true)
const clear=ref(true)
</script>

<template>
  <figure class="turns">
    <div class="choose">
      <button type="button" v-for="(s,i) in ['重新送入语音','跳过新输入']" :key="s"
        :aria-pressed="refresh===(i===0)" @click="refresh=i===0">{{s}}</button>
    </div>
    <div class="choose">
      <button type="button" v-for="(s,i) in ['撤销待播声音','继续播放旧队列']" :key="s"
        :aria-pressed="clear===(i===0)" @click="clear=i===0">{{s}}</button>
    </div>
    <div class="trace" aria-live="polite">
      <div>
        <strong>停止前</strong>
        <span>模型仍在回答，已暂存一份分数</span>
        <small>用户已经改口，播放器仍在放旧回答。</small>
      </div>
      <div>
        <strong>停止调用</strong>
        <span>接口返回静音，内部轮次未结束</span>
        <small>原分数未取走。{{clear ? '丢弃应用层 360 毫秒旧声音。' : '应用层 360 毫秒旧声音仍在队列里。'}}</small>
      </div>
      <div>
        <strong>解除停止</strong>
        <span :class="{warn:!refresh}">{{refresh ? '预填充新语音，生成新的分数' : '跳过预填充，仍是旧分数'}}</span>
        <small>下一次生成读取{{refresh ? '新' : '旧'}}分数。若指定候选为 listen，控制器仍改写为 tts_bos。</small>
      </div>
    </div>
    <div class="report" aria-live="polite">
      <b>下一次解码依据</b><span>{{refresh ? '更新后的输入' : '停止前的输入'}}</span>
      <b>旧声音最后可听</b><span>窗口起点后 {{clear ? '1,160' : '1,520'}} 毫秒</span>
    </div>
    <figcaption>上方表示调用次序。两条路径都指定同一候选，以便观察控制逻辑。下方的时刻沿用前图的停止与缓冲假设，只计旧声音。重新生成的内容和时刻没有预设。</figcaption>
  </figure>
</template>

<style scoped>
.turns{margin:1.5rem 0;border:1px solid var(--vp-c-divider);border-radius:12px;padding:clamp(9px,2vw,18px);font-size:.9rem;line-height:1.65}
.choose{display:flex;gap:6px;margin-bottom:6px}
button{padding:6px 2px;flex:1;background:var(--vp-c-bg-soft);border-radius:7px}
button[aria-pressed=true]{background:#126861;color:white}
.choose+.choose button[aria-pressed=true]{background:#415994}
button:focus-visible{outline:2px solid var(--vp-c-brand-1);outline-offset:3px}
.trace{padding:12px 0 0 6px}
.trace>div{position:relative;display:grid;grid-template-columns:5.5em 1fr;gap:3px;padding:0 0 15px 16px;border-left:2px solid var(--vp-c-divider)}
.trace>div:last-child{border-color:transparent}
.trace>div:before{content:'';position:absolute;top:0.43em;left:-6px;width:10px;height:10px;border-radius:50%;background:var(--vp-c-brand-1)}
small{grid-column:2}small,figcaption{color:var(--vp-c-text-2);font-size:.84rem}
.warn{color:var(--vp-c-danger-1)}
.report{display:grid;grid-template-columns:auto 1fr;gap:5px 12px;background:var(--vp-c-bg-soft);padding:9px;border-radius:8px;font-variant-numeric:tabular-nums}
figcaption{margin-top:12px}
@media(max-width:480px){.trace>div{display:block}.trace strong,.trace small{display:block}.report{grid-template-columns:1fr;gap:1px}.report b+span{padding-bottom:4px}.choose{font-size:.8rem}}
</style>
