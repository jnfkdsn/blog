<script setup>
import {computed, ref} from 'vue'
import Panel from './Panel.vue'
const cut = ref(1)
const extra = ref(false)
const ops = [{name:'乘法', read:['x','w'], give:'c'}, {name:'偏置', read:['c','b'], give:'z'}, {name:'激活', read:['z'], give:'y'}]
const result = computed(()=>{
  const prefix = ops.slice(0,cut.value)
  const defs = prefix.map(o=>o.give)
  // Walk backwards from the return. Values defined later do not cross this cut.
  const live = new Set(extra.value ? ['c', 'y'] : ['y'])
  for (const op of ops.slice(cut.value).reverse()) {
    live.delete(op.give)
    for (const x of op.read) live.add(x)
  }
  const inputs = prefix.flatMap(o=>o.read).filter(x=>!defs.includes(x))
  return [
    ['区域输入',inputs],
    ['内部定义',defs],
    ['区域交付',defs.filter(x=>live.has(x))],
    ['宿主另留',[...live].filter(x=>!defs.includes(x))]
  ]
})
</script>
<template>
  <Panel title="从第一个操作开始，移动编译区域的出口">
    <span class="sub">无回调。只计算跨界用途。点选区域的最后一个操作。</span>
    <div class="line">
      <button class="node" v-for="(op,i) in ops" :key="op.give" :class="{now:i<cut}"
              :aria-pressed="i+1===cut" @click="cut=i+1">
        {{op.name}} → {{op.give}}<span class="sub">{{i+1===cut?'到此交还':i<cut?'区域内':'区域外'}}</span>
      </button>
    </div>
    <div class="switches"><button :aria-pressed="!extra" @click="extra=false">客户取 y</button><button :aria-pressed="extra" @click="extra=true">客户取 c 和 y</button></div>
    <div aria-live="polite">
      <div class="row" v-for="[name,xs] in result" :key="name"><b>{{name}}</b><span class="mono">{{xs.join(' , ')||'∅'}}</span></div>
      <div class="note">{{cut===1?'b 稍后才用。它在出口仍活跃，由宿主一直持有。':extra?'乘积 c 还有外部使用，必须保留到交付。':'乘积 c 已在区域内用完。'}}</div>
    </div>
  </Panel>
</template>
