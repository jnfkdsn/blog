<script setup>
import { ref, computed } from 'vue'
import Panel from '../planning/Diagram.vue'
const mode=ref(1)
const missing=ref(false)
const pick=computed(()=>mode.value ?
 ['计划中的第 7 项','列偏置、同步、版本 1',missing.value?'实现表没有兼容项':'本地表绑定 post_v1','部署者能单独换表或实现，仍需重新核实契约。']:
 ['模块内部的表项','链接时引用内部 post',missing.value?'外部表缺项不影响此内部函数':'装载后引用本次的 post','本例把 post 链入模块，不向外部实现表查找它。'])
</script>

<template>
  <Panel title="部署端要重新建立哪一项联系">
    <div class="switches"><button v-for="(n,i) in ['随模块链接','从外部表绑定']" :key="n" :aria-pressed="mode===i" @click="mode=i">{{n}}</button></div>
    <label><input v-model="missing" type="checkbox"> 撤下外部表的后处理实现</label>
    <div class="row" v-for="(n,i) in ['制品','约定','装载时']" :key="n"><span>{{n}}</span><span :class="{alert:missing&&mode&&i===2}">{{pick[i]}}</span></div>
    <div class="note" aria-live="polite">{{pick[3]}}</div>
  </Panel>
</template>
