<script setup>
import { computed, ref } from 'vue'
import Panel from './StorageFigure.vue'

const sig = ref('ty')
const readable = ref(true)
const packed = ref(true)
const pair = computed(() => sig.value.length === 2)
const dest = computed(() => pair.value ? 't' : 'y')
const name = computed(() => 'row_' + (packed.value ? 'p3' : 'all') + '_' +
  (readable.value ? 'save' : 'redo') + '_' + (pair.value ? 'yt' : 'y'))
const values = { t:'3, −1, 1', y:'0, −4, −2' }
</script>

<template>
  <Panel>
    <strong>同一行分数，三种返回要求</strong>
    <div class="controls">返回
      <button v-for="s in ['y','yt','ty']" :key="s" :aria-pressed="sig===s" @click="sig=s">{{ s==='y' ? 'y' : '(' + s[0] + ', ' + s[1] + ')' }}</button>
    </div>
    <div class="controls">输出
      <button v-for="r in [true,false]" :key="String(r)" :aria-pressed="readable===r" @click="readable=r">{{ r?'可读写':'只写' }}</button>
    </div>
    <div class="controls">输入
      <button v-for="p in [true,false]" :key="String(p)" :aria-pressed="packed===p" @click="packed=p">{{ p?'行优先':'列优先' }}</button>
    </div>
    <div class="steps" aria-live="polite">
      <div><b>选择的 C 函数</b> <span>{{ name }}</span></div>
      <div>第一遍求最大值 3{{ readable ? '，把分数写入 '+dest : '，不写输出' }}</div>
      <div>第二遍{{ readable ? '从 '+dest+' 读回' : '重新算分数' }}，写 y{{ !readable && pair ? ' 和 t' : '' }}</div>
      <div><b>调用者收到的第 0 行</b>
        <div v-for="(key,i) in sig.split('')" :key="key">第 {{ i+1 }} 项　{{ key }} = [{{ values[key] }}]</div>
      </div>
    </div>
    <figcaption>固定两行三列，偏置连续。只交换两份结果时，留意哪一处随之改变。</figcaption>
  </Panel>
</template>

<style scoped>
.steps{display:grid;gap:5px}
.steps>div{border-radius:6px;background:var(--paper);padding:7px 10px}
.steps span{display:block;color:var(--accent);font-family:var(--vp-font-family-mono)}
</style>
