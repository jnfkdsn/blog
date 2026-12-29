<script setup>
import {ref, computed} from 'vue'
import Panel from './Panel.vue'
const tests = [
  {label:'两个结果', left:'c[0,0]', right:'y[0,0]', action:'写 y[0,0] = −91', next:-91, why:'必须独立的两个结果不能共用这格数据。'},
  {label:'输入与返回', left:'输入 x[0]', right:'返回值[0]', action:'写返回值 = 12', next:12, why:'输入在函数内部未被改写，调用者事后的写入仍可能改变它。'},
  {label:'两次请求', left:'保留的旧结果', right:'本次结果', action:'第二次写出 8', next:8, why:'旧结果尚未被放弃，新的写入已覆盖了它。'}
]
const test = ref(0)
const item = computed(()=>tests[test.value])
const written = ref(false)
function change(i) { test.value=i; written.value=false }
</script>
<template>
  <Panel title="相同的两份读数，经一次写入后还能保持吗？">
    <div class="switches">
      <button v-for="(t,i) in tests" :key="i" :aria-pressed="i===test" @click="change(i)">{{t.label}}</button>
    </div>
    <div class="sub">{{test===2?'两份缓冲区预填 5，先保留第一次返回的 5。':'写入前，两个位置都读到 5。'}}</div>
    <div aria-live="polite" class="line">
      <div v-for="shared in [false,true]" :key="String(shared)" class="node" :class="{now:shared&&written}">
        <b>{{shared?'同一格':'独立两格'}}</b>
        <div class="cells">
          <span>{{item.left}}<strong>{{shared&&written?item.next:5}}</strong></span>
          <span>{{item.right}}<strong>{{written?item.next:5}}</strong></span>
        </div>
        <div class="sub">{{shared?'都指向 A':'分别指向 A 和 B'}}</div>
      </div>
    </div>
    <div class="switches"><button @click="written=!written">{{written?'恢复初值':item.action}}</button></div>
    <div class="note">{{written?item.why:'预测左边的旧值是否会受到右边写入的影响。'}}</div>
  </Panel>
</template>
<style scoped>
.cells{display:grid;grid-template-columns:1fr 1fr;gap:6px;font-size:.82rem;margin:10px 0}
.cells strong {display:block;background:var(--vp-c-bg-soft);font:600 1.16rem/2 var(--vp-font-family-mono);margin-top:4px;border-radius:6px}
</style>
