<script setup>
import {ref} from 'vue'
const speech=ref(true)
</script>

<template>
  <figure class="omni-path">
    <div class="toggle">
      <button v-for="(name,i) in ['只要文字','同时生成语音']" :key="name" type="button"
        :aria-pressed="speech===(i===1)" @click="speech=i===1">{{name}}</button>
    </div>
    <div class="flow">
      <div class="node"><b>画面与录音</b>视觉编码器 · 音频编码器</div>
      <div class="node"><b>用户文字</b>谁按的时候响了？</div>
      <div class="across arrow">↓　排入输入序列，标出音画时间　↓</div>
      <div class="across core"><b>Thinker</b>理解音画关系，逐步生成回答</div>
      <div class="across arrow">↓</div>
      <div class="node" :class="{dim:!speech}"><b>音画隐藏表示</b>取下标 24，投影</div>
      <div class="node reply"><b>回答「第二个人」</b>
        {{ speech ? '用户文字和回答的嵌入分别投影' : '文字交给用户，计算到此结束' }}
      </div>
      <template v-if="speech">
        <div class="across arrow">↓　两路条件，另加说话人等控制信息　↓</div>
        <div class="across voice"><b>Talker 主干 · 沿时间推进</b>根据条件和此前声码预测本帧第 0 本</div>
        <div class="across arrow">↓　主干状态和第 0 本的编号</div>
        <div class="across node"><b>帧内预测器 · 沿码本推进</b>依次补齐第 1 到第 15 本</div>
        <div class="across arrow">↓　每帧 16 枚编号，分成两路使用　↓</div>
        <div class="node"><b>↺ 下一步 Talker</b>汇总嵌入，接着生成下一帧</div>
        <div class="node reply"><b>Code2Wav</b>从已生成的帧恢复波形</div>
      </template>
    </div>
    <figcaption>这里画的是信息依赖。可切换输出要求。{{speech ? '同一行文字可以配合不同的发声线索。分支之间能否并行，还要看调用接口。' : '图像和声音仍参与文字预测。只省去了生成回答声音的计算。'}}</figcaption>
  </figure>
</template>

<style scoped>
.omni-path{margin:1.45rem 0;padding:clamp(9px,2vw,18px);border-radius:12px;border:1px solid var(--vp-c-divider);font-size:.87rem;line-height:1.6}
.toggle{display:flex;gap:6px;margin-bottom:14px}
button{flex:1;background:var(--vp-c-bg-soft);border-radius:6px;padding:6px}
button[aria-pressed=true],.core{background:#126861;color:white}
button:focus-visible{outline:2px solid var(--vp-c-brand-1);outline-offset:3px}
.flow{display:grid;grid-template-columns:1fr 1fr;gap:5px;text-align:center}
.across{grid-column:1/-1}
.node,.core,.voice{text-wrap:balance;padding:8px;border-radius:8px;display:flex;flex-direction:column;justify-content:center}
.node{background:var(--vp-c-bg-soft)}
.voice{background:#415994;color:white}
.reply{border:1px solid var(--vp-c-brand-1)}
.dim{color:var(--vp-c-text-2);border:1px dashed var(--vp-c-divider)}
.arrow,figcaption{font-size:.85rem;color:var(--vp-c-text-2)}
figcaption{margin-top:12px}
b{font-size:.95rem}
@media(max-width:450px){.omni-path{font-size:.8rem}.node{padding:7px 5px}b{font-size:.84rem}.arrow{font-size:.76rem}}
</style>
