<script setup>
import { computed,ref } from 'vue'
import Panel from './StorageFigure.vue'

const exact = ref(true)
const early = ref(false)
const paths = computed(() => {
  const list = exact.value ? [] : [['主机','为 129 条记录预留空间']]
  list.push(['生产流','两次扫描结束，设备长度为 43'])
  if (early.value) list.push(['生产流','发出 ready'])
  if (exact.value) list.push(['主机','取回长度 43，申请 43 格'])
  if (early.value) list.push(['消费流','尝试读尚未写入的槽，结果无保证'])
  list.push(['生产流','写入 43 条记录'])
  if (!early.value) list.push(['生产流','发出 ready'],['消费流','读取长度与 43 条记录'])
  return list
})
</script>
<template>
  <Panel>
    <strong>129 项输入的两种交接</strong>
    <div class="controls" role="group" aria-label="分配方式">
      <button :aria-pressed="exact" @click="exact=true">精确分配</button>
      <button :aria-pressed="!exact" @click="exact=false">预留上界</button>
    </div>
    <label><input type="checkbox" v-model="early"> 假设提前在扫描后发出事件</label>
    <div aria-live="polite">
      <div v-for="([who,task],i) in paths" :key="i" class="event">
        <span>{{i+1}}</span><b>{{who}}</b><span :class="{warning:early&&who==='消费流'}">{{task}}</span>
      </div>
      <div class="note" v-if="early">提前发出事件后，等待它也不能保证记录可读。这里列出一种可能出错的顺序。</div>
      <div class="note" v-else>{{exact?'主机先拿到长度，随后才能传入输出指针。':'主机可以提前提交写入与消费。'}}消费流等写完再读。</div>
    </div>
    <figcaption>图示依赖允许的一种执行次序。省略提交动作与最后的主机验算，行高不表示耗时。</figcaption>
  </Panel>
</template>
<style scoped>
.storage-plot label input[type=checkbox]{flex:0 0 auto;min-width:0}
.event{display:grid;grid-template-columns:1.4em 3.4em 1fr;gap:.3em;background:var(--paper);margin:4px 0;border-radius:5px;padding:.35em .5em}
.event b{color:var(--accent)}
</style>
