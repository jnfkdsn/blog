<script setup>
import {ref,computed} from 'vue'
const actions=[
  ['A','push','v2.3','初始化 x 为 10。'],
  ['A','AH',null,'把初值交给 H。H 本身还没有访问过。'],
  ['H','push','v2.1','进入循环头，H 的 φ 结果在整个子树中可见。'],
  ['T','push','v2.4','先用 v2.1 做加法，再把新定义压栈。'],
  ['T','TJ',null,'T 这一路把加过的值送到 J。'],
  ['T','pop',null,'离开 T 的子树。保留已填的格子，撤回 T 的定义。'],
  ['F','FJ',null,'F 没有写 x，仍然看到循环头的值。'],
  ['J','push','v2.2','J 和 T、F 是兄弟，进入 J 后由它的 φ 定义新值。'],
  ['J','JH',null,'在回边上补上 H 的另一个输入。'],
  ['J','pop',null,'离开 J，栈顶恢复到循环头的值。'],
  ['X','ret',null,'X 读 v2.1，零次迭代也有值可取。'],
  ['H','pop',null,'退出 H 的子树，A 的定义仍在。'],
  ['A','pop',null,'改名完成。所有入边都已经填好。']
]
const step=ref(1)
const frame=computed(()=>{
  const stack=[],args={}
  for(const [,op,name] of actions.slice(0,step.value)){
    if(op==='push')stack.push(name)
    else if(op==='pop')stack.pop()
    else if(op!=='ret')args[op]=stack[stack.length-1]
  }
  const [b,op,,note]=actions[step.value-1]
  return {stack,args,b,op,note}
})
</script>
<template>
  <figure aria-label="栈顶与两条 φ 的四个输入">
    <div class="actions">
      <button :disabled="step===1" @click="step--">上一步</button>
      <button :disabled="step===actions.length" @click="step++">下一步</button>
      <button @click="step=6">离开 T</button>
      <button @click="step=1">重来</button>
    </div>
    <div aria-live="polite">
      <b>{{ step }} / {{ actions.length }}　{{ frame.b }} 块</b>
      <div class="stack">栈底 <span v-for="v in frame.stack" :key="v">{{v}}</span> {{frame.stack.length ? '↑ 顶' : '空'}}</div>
      <div class="rows">
        <template v-for="[dest,first,second] in [['H · v2.1','AH','JH'],['J · v2.2','TJ','FJ']]" :key="dest">
          <b>{{dest}}</b>
          <span v-for="edge in [first,second]" :key="edge" :class="{on: frame.op===edge}">{{edge[0]}} → {{frame.args[edge] || '…'}}</span>
        </template>
      </div>
      <div class="note">{{ frame.note }}</div>
    </div>
  </figure>
</template>
<style scoped>
figure{border-radius:14px;border:1px solid var(--vp-c-divider);margin:1.5rem 0;padding:14px;font-size:14px}
.actions,.stack{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:10px}
.stack{margin-top:8px;min-height:36px}
.stack span:last-child,button,.on{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1)}
button,span{background:var(--vp-c-bg-soft);padding:5px 8px;border-radius:6px}
button{color:var(--vp-c-brand-1);font-weight:600}
button:disabled{opacity:.45;cursor:default}
.rows{display:grid;grid-template-columns:auto 1fr 1fr;align-items:center;gap:6px;font:14px var(--vp-font-family-mono);line-height:1.7}
.note{margin-top:12px;min-height:3.5em}
@media(max-width:400px){.rows{font-size:12px;gap:3px}.rows span{padding:6px 3px;text-align:center}.stack span{padding:3px}}
</style>
