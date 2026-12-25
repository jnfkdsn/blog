<script setup>
import {computed, ref} from 'vue'
import '../recovery/trace.css'
import data from '../../../../../examples/inference-systems/results/decoding/parser.json'
const key = '{"k', item = '["k'
const prefix = ref(item), stage = ref(1), index = ref(0)
const paths = computed(()=>data.stacks[prefix.value][stage.value])
const frames = computed(()=>paths.value[index.value] ?? [])
const suffix = computed(()=>['','"', '":'][stage.value])
function move(p, step) {
  prefix.value=p
  stage.value=step
  index.value=0
}
const next = computed(()=>{
  const top=frames.value.at(-1)
  return top ? top.split('·')[1][0] : ''
})
const reason=computed(()=>{
  if(!stage.value) return '栈顶的 S 正在等关引号。下方的调用者已经记下返回位置。'
  if(stage.value===1) {
    if(prefix.value===key) return 'S 返回到对象规则 O。现在轮到冒号。'
    return index.value===0 ? 'S 和这一层 V 都已返回。R 取空串后也立即返回，现在可以关闭数组。' :
        'S 和这一层 V 都已返回。R 选择继续读元素，先等一个逗号。'
  }
  if(!paths.value.length) return '冒号匹配失败。两条解释都没有后继，整个词元 788 被拒绝。撤销后仍能试别的词元。'
  return '两个字节都匹配成功。O 调用 V 读取对象的值，四种选择都还可能成功。'
})
</script>
<template>
<figure class="restore-fig">
  <strong>词元 788 在两处调用中的返回路径</strong>
  <div class="opts">
    <button v-for="p in [key,item]" :key="p" :aria-pressed="prefix===p" @click="move(p,stage)">{{p===key?'对象的键':'数组元素'}}</button>
  </div>
  <div class="opts">
    <button v-for="(action,i) in ['撤销试读','读完引号','再读冒号']" :key="action" :aria-pressed="stage===i" @click="move(prefix,i)">{{action}}</button>
  </div>
  <div aria-live="polite">
    <div class="input">原前缀 <span>{{prefix}}</span>　试读 <span :class="paths.length?'teal':'gold'">{{suffix||'无'}}</span></div>
    <div v-if="paths.length>1" class="opts branches">
      <button v-for="(path,i) in paths" :key="i" :aria-pressed="index===i" @click="index=i">等 {{path.at(-1).split('·')[1][0]}}</button>
    </div>
    <div v-if="frames.length" class="layers">
      <div v-for="(frame,i) in [...frames].reverse()" :key="i" :class="i?'blue':'teal'">
        <small>{{i?'返回到':'栈顶'}}</small><span>{{frame}}</span>
      </div>
    </div>
    <div v-else class="reject gold">可用解析栈为 0</div>
    <div class="note">{{reason}}<div v-if="next">当前这条栈等待 <b>{{next}}</b></div></div>
  </div>
  <figcaption>各行的圆点表示恢复执行的位置。栈顶在最上方，省略最外层的启动帧。切换前缀可以比较同一试读步骤。</figcaption>
</figure>
</template>
<style scoped>
.input span,.layers span,.note b {font:600 1rem/1.55 var(--vp-font-family-mono);letter-spacing:.055em}
.input span,.reject {border-radius:.3rem;padding:.12rem .32rem}
.layers,.reject {margin-top:.8rem}
.layers>div {display:flex;align-items:center;gap:.75rem;border-radius:.35rem;padding:.28rem .7rem;margin:.18rem 0}
.layers small {display:inline-block;min-width:3em;text-align:right}
.branches button {padding:.22rem .48rem}
</style>
