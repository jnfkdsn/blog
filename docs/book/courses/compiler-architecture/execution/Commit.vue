<script setup>
import { ref, computed } from 'vue'
import Panel from '../planning/Diagram.vue'
const staged=ref(true)
const observe=ref(false)
const data=[3,-16,7,2,4,-99,-99,-99]
const publicData=computed(()=>staged.value?data.map(()=>-99):data)
</script>

<template>
  <Panel title="在后处理的第一次写入后中断">
    <div class="switches"><button :aria-pressed="!staged" @click="staged=false">直接写出</button><button :aria-pressed="staged" @click="staged=true">私有暂存</button></div>
    <label><input type="checkbox" v-model="observe"> 中断前发送一次回调</label>
    <div class="sub">两行依次为 C 和 Y，初始值全为 −99。</div>
    <template v-for="(group,i) in [data,publicData]" :key="i">
      <b>{{i?'错误返回后，调用者的数组':staged?'中断时，私有数组的已写部分':'中断时，直接写入的数组'}}</b>
      <div class="boxes" style="--cols:4"><div v-for="(v,j) in group" :key="j" class="node" :class="{now:v!==-99,alert:i && v!==-99}">{{!i && staged && j>4?'未写':v}}</div></div>
    </template>
    <div class="note" aria-live="polite">提交次数 0，公开数组改变 {{staged?0:5}} 项。{{observe?'外部已收到 4。':'没有通知外部。'}}</div>
  </Panel>
</template>
