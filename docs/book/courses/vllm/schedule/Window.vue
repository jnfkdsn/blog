<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const k=ref(2)
const enabled=ref(true)
const variants=[['只续写',128,128],['默认计分',0,0],['从行 63 计分',128,48],['从行 64 计分',128,64]]
const row=computed(()=>variants[k.value])
const first=computed(()=>enabled.value && row.value[1]>112?'V':'U')
</script>
<template>
  <figure class="ve" aria-label="等待队列中 U 与 V 的探测、复用和入场次序">
    <div class="controls">
      <button v-for="i in [false,true]" :key="String(i)" type="button" :aria-pressed="enabled===i" @click="enabled=i">{{i?'窗口 2':'关闭窗口'}}</button>
    </div>
    <div class="dim">先到的 U 始终只续写。改变 V 的要求</div>
    <div class="controls">
      <button v-for="(v,i) in variants" :key="i" type="button" :aria-pressed="k===i" @click="k=i">{{v[0]}}</button>
    </div>
    <div aria-live="polite">
      <div v-for="r in [['U',113,112,112],['V',129,row[1],row[2]]]" :key="r[0]" class="line">
        <div class="subtitle"><b>{{r[0]}} · {{r[1]}} 项</b><span class="extra">{{enabled?'排序探测 '+r[2]:'无排序探测'}}</span></div>
        <div class="strip"><span v-if="r[3]" class="history" :style="{flex:r[3]}"></span><span class="solid" :style="{flex:r[1]-r[3]}"></span><span v-if="r[0]==='U'" style="flex:16"></span></div>
        <div class="subtitle"><span class="label">实际复用 {{r[3]}}</span><span class="focus">需算 {{r[1]-r[3]}} 行</span></div>
      </div>
      <div class="box space"><b>{{first}} 先入批</b>　两次共算 {{130-row[2]}} 行</div>
    </div>
    <figcaption>开关窗口都用同一份输入。默认计分与显式从行 63 计分要求相同的目标。后两种设置都显式允许读取前缀。</figcaption>
  </figure>
</template>
