<script setup>
import { computed, ref } from 'vue'

// One row per observation in placement.cpp. The keys in order refer to
// operation identities; only the parent list and the return operand change.
const options = [
  { label: '原函数', order: ['one', 'sum', 'ret'], msg: '返回操作只有一个输入，它引用 y。构造器的插入点已经移到返回之前。' },
  { label: '插入加法', order: ['one', 'sum', 'twice', 'ret'], msg: '新加法的左右两个输入都读 y。返回操作还没改，所以 y 一共被用三次。' },
  { label: '改接返回', order: ['one', 'sum', 'twice', 'newret'], msg: '返回改读 z，y 少了一处使用。现在两处使用都属于第二条加法。' },
  { label: '移出定义', order: ['one', 'twice', 'newret'], msg: '插入点移到第二条加法前。移出第一条加法后，两个槽仍引用它的结果。此时不能交给下一步编译。' },
  { label: '及时插回', order: ['one', 'sum', 'twice', 'newret'], msg: '在守卫生效期间把定义插到使用者前，再恢复插入点。验证通过，传入 10 得到 22。' },
  { label: '延后插回', order: ['one', 'twice', 'sum', 'newret'], msg: '先恢复插入点，再插回定义。两个槽仍然指向 y，但执行到 z 时还没有算出 y，验证失败。' },
]
const lines = {
  one: ['%one = constant 1'],
  sum: ['%y = addi %x, %one'],
  twice: ['%z = addi ', '%y', ', ', '%y'],
  ret: ['return ', '%y'],
  newret: ['return %z']
}
const step = ref(3)
const item = computed(() => options[step.value])
const uses = computed(() => item.value.order.flatMap(id => lines[id]).filter(s => s === '%y').length)
function pointedAt(id) {
  return step.value === 3 ? id === 'twice' : id === 'ret' || id === 'newret'
}
</script>

<template>
  <figure class="placement" aria-label="移动加法前后的块内顺序、插入点和使用次数">
    <div class="steps" role="group" aria-label="构造步骤与两种插回方式">
      <button v-for="({label}, k) in options" :key="label" type="button"
        :aria-pressed="step === k" @click="step = k">{{ k < 4 ? k+1 : k === 4 ? '5a' : '5b' }} {{ label }}</button>
    </div>
    <div class="view">
      <div class="block">
        <div class="label">入口块　参数 %x</div>
        <div v-for="id in item.order" :key="id" class="op"
          :class="{def:id==='sum', point:pointedAt(id)}">
          <span v-if="pointedAt(id)" class="cursor">插入点</span>
          <span v-for="(piece,n) in lines[id]" :key="n" :class="{use:piece === '%y'}">{{ piece }}</span>
        </div>
      </div>
      <div class="facts">
        <div v-if="step === 3" class="outside">
          块外，仍然存活
          <div class="op def">{{ lines.sum[0] }}</div>
        </div>
        <div v-else class="inside">%y 的定义在块内</div>
        <div class="counts">%y 的使用点 <strong>{{ uses }}</strong> 处</div>
      </div>
    </div>
    <figcaption aria-live="polite">{{ item.msg }}</figcaption>
  </figure>
</template>

<style scoped>
.placement {margin:20px 0;container-type:inline-size;border:1px solid var(--vp-c-divider);border-radius:14px;padding:clamp(10px,2.7vw,18px);font-size:14px;line-height:1.65}
.steps {display:grid;grid-template-columns:repeat(3,1fr);gap:6px}
.steps button {border:1px solid var(--vp-c-divider);border-radius:7px;min-height:36px;padding:4px 2px;font-size:14px;color:var(--vp-c-text-1);cursor:pointer}
.steps button[aria-pressed=true] {color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft);border-color:currentColor;font-weight:600}
.steps button:focus-visible {outline:2px solid var(--vp-c-brand-1);outline-offset:2px}
.view {display:grid;grid-template-columns:1.25fr 1fr;gap:12px;align-items:center;margin:16px 0 10px}
.block {border:1px solid var(--vp-c-divider);padding:10px;border-radius:8px;min-height:203px}
.op {position:relative;white-space:pre;line-height:32px;font:14px/32px var(--vp-font-family-mono);padding:0 4px;border-radius:4px}
.label {color:var(--vp-c-text-2);line-height:28px;margin-bottom:3px}
.op.def {background:var(--vp-c-bg-soft);font-weight:600}
.use {font-weight:700;background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);outline-offset:2px;text-decoration:underline}
.point {margin-top:17px}
.point::before {content:'';position:absolute;top:-9px;left:0;right:0;border-top:1px dashed var(--vp-c-brand-1)}
.cursor {position:absolute;top:-19px;right:0;color:var(--vp-c-brand-1);background:var(--vp-c-bg);padding-left:7px;font:12px/20px var(--vp-font-family-base)}
.facts {display:grid;gap:9px;text-align:center}
.outside {border:1px dashed var(--vp-c-text-2);border-radius:8px;padding:6px}
.outside .op {margin-top:5px}
.counts strong {font-size:18px;color:var(--vp-c-brand-1)}
figcaption {min-height:3.3em}
@container (max-width:460px) {
  .steps {grid-template-columns:repeat(2,1fr)}
  .view {grid-template-columns:1fr;gap:5px}
  .facts {gap:3px;min-height:106px;align-content:center}
  figcaption {min-height:5em}
}
@container (max-width:270px) {.op,.steps button{font-size:12px}}
</style>
