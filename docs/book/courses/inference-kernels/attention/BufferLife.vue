<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const joint=ref(false),s=ref(3)
const step=['TMA 开始填充 K₀、V₀','两块搬运都已完成','甲、乙均已提交 QK₀ᵀ','甲完成 K₀ 的读取','乙也完成 K₀ 的读取','甲、乙提交并完成 P₀V₀']
const free=computed(()=>s.value>=(joint.value?5:4))
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">双缓冲的第 0 号槽，何时能写入 K₂</div>
<div class="options"><button v-for="(v,i) in ['K、V 分别归还','整对一起归还']" :aria-pressed="joint===!!i" @click="joint=!!i">{{v}}</button></div>
<div v-for="(v,i) of step" class="step" :class="{past:i<s,now:i===s}"><b>{{i+1}}</b>{{v}}</div>
<label class="line">事件 {{s+1}}<input type="range" min="0" max="5" v-model.number="s"></label>
<div class="answer" aria-live="polite">{{free?'K₀ 已归还，允许提交 K₂ 的搬运。':s<1?'还在写入第 0 代。':s<4?'仍有消费者没有完成 K₀ 的使用。':'两组都用完了 K₀，却还未归还 V₀。共用通知会延后下一次 K 搬运。'}}</div>
</div><figcaption>沿同一物理槽观察两组消费者。为突出覆盖条件，省略另一槽的操作。事件间距不表示周期。</figcaption></figure>
</template>
<style scoped>.step{padding:4px 8px;color:var(--hint)}.step b{display:inline-block;width:24px}.step.past{color:var(--text)}.step.now{background:var(--tile);color:var(--ac);border-radius:6px}</style>
