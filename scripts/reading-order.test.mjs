import assert from 'node:assert/strict'
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createMarkdownRenderer } from 'vitepress'
import { buildDirectory, readBook, writeAliases } from './book.mjs'
import { labPages, labRoutes } from './lab-pages.mjs'
import labPaths from '../docs/[lab].paths.mjs'
import { directReadings, filterDirectory, directoryQuery, outlineScore } from '../docs/.vitepress/theme/directory.mjs'
import { tokenize } from './search.mjs'
import { buildReadingOrder } from './reading-order.mjs'

const docs = fileURLToPath(new URL('../docs/', import.meta.url))
const md = await createMarkdownRenderer(docs, { highlight: () => '' })

test('Chinese phrases remain searchable alongside IR names and code', () => {
  const title = tokenize('把类型规则写成检查器')
  assert(tokenize('类型规则').every(t => title.includes(t)))
  assert.deepEqual(tokenize('MLIR与C++、scf.if 和 φ'), ['MLIR', '与', 'C++', 'scf.if', '和', 'φ'])
  assert.deepEqual(tokenize('scf.for iter_args', 'title'), ['scf.for', 'scf', 'for', 'iter_args', 'iter', 'args'])
  assert(!tokenize('scf.forall', 'text').includes('scf.for'))
  assert.deepEqual(tokenize('控制流图'), ['控制', '制流', '流图'])
})

test('directory links to published sections and ranks introductory lessons above mentions', () => {
  const library = readBook(docs)
  const catalog = buildDirectory(md, docs, library)
  const find = q => filterDirectory(catalog, q).flatMap(([, courses]) => courses.flatMap(c => c.matches))
  const kernels = catalog.filter(c => c.slug === 'inference-kernels')
  const lessons = q => filterDirectory(kernels, q).flatMap(([, cs]) => cs.flatMap(c => c.matches))
  const paths = q => lessons(q).map(r => r.link)
  const tma = paths('TMA')
  assert(tma.some(path => path.endsWith('/attention/hopper.html')))
  assert(tma.some(path => path.endsWith('/capstone/tma.html')))
  assert(!tma.some(path => path.endsWith('/attention/combine.html')))
  assert(paths('分组量化').some(path => path.endsWith('/precision/groups.html')))
  const split = paths('Split-KV')
  assert(split[0]?.endsWith('/decoding/split.html'))
  for (const name of ['SplitKV', 'split_kv', 'Ｓｐｌｉｔ‑ＫＶ']) assert.deepEqual(paths(name), split)
  const entry = { title: '在线 Softmax', text: '下一个 block', keys: [], trail: '' }
  assert.equal(outlineScore(entry, directoryQuery('TMA')), 0)
  assert.equal(outlineScore({ ...entry, keys: ['Split-KV'] }, directoryQuery('splitkv')), 6)
  assert(outlineScore({ ...entry, text: '使用TMA搬运' }, directoryQuery('tma')) > 0)
  assert.equal(directoryQuery('C++').match('C++ 接口'), 2)
  assert.equal(directoryQuery('scf.for').match('scfXfor'), 0)
  assert.equal(directoryQuery('scf.for').match('scf.forall'), 0)
  assert.equal(directoryQuery('scf.for').match('循环 scf.for 的写法'), 2)
  assert(paths('速度交点')[0]?.endsWith('/precision/turning.html'))
  assert(paths('W4').some(p => p.endsWith('/precision/groups.html')))
  assert(paths('W8').some(p => p.endsWith('/precision/int8.html')))

  const inCourse = (slug, query) => directReadings(catalog.filter(c => c.slug === slug), query)
  const quantTerm = directoryQuery('量化')
  for (const text of ['循环向量化', '标量化']) assert.equal(quantTerm.match(text), 0)
  assert.equal(directoryQuery('量化方案').match('向量化方案'), 0)
  assert.equal(directoryQuery('量化方案').match('向量化与量化方案'), 2)
  for (const text of ['按轴量化', '向量化与量化', '向量量化', '面向量化模型']) assert(quantTerm.match(text), text)
  const quant = inCourse('mlir', '量化')
  assert(quant[0]?.link.includes('/domains/grid.html'))
  assert(!find('量化').some(r => r.link.endsWith('/buffers/loops.html') || r.link.includes('/mlir/vectors/')))
  assert(inCourse('mlir', '向量化')[0]?.link.includes('/vectors/'))
  for (const [slug, term, path] of [
    ['mlir', '循环携带变量', 'representation/loop-carried-values'],
    ['mlir', '误编译', 'tools/failure'],
    ['compiler-architecture', '图融合', 'planning/interface'],
    ['compiler-architecture', '增量分析', 'planning/update'],
    ['computer-architecture', '时钟偏斜', 'circuits/clock'],
    ['computer-architecture', '超前进位加法器', 'circuits/prefix'],
  ]) assert(inCourse(slug, term).some(r => r.link.includes('/' + path + '.html')), term)

  for (const [query, file] of Object.entries({
    BPE: 'bpe', 教师强制: 'teacher-forcing', 权重绑定: 'tying',
    迭代支配边界: 'placement', 封闭基本块: 'sealed', 工作队列: 'fixed-point', 临界边: 'copies',
    死存储消除: 'stores', 分析失效: 'invalidation', 标量收尾: 'vectorization',
    依赖距离: 'dependences', 数据复用: 'tiling', 用例缩减: 'reduction', 优化收益: 'cost',
    栈对齐: 'abi', 树覆盖: 'cover', 复制环: 'parallel', 线性扫描: 'scan',
    活跃空洞: 'color', 栈帧布局: 'frame', 重定位: 'object', 后端调试: 'diagnose',
    pratt: 'binding-power', LALR: 'lookahead', 确定赋值: 'fallthrough', 支配关系: 'dominance',
    别名: 'views', 短路: 'expressions', OpBuilder: 'building-ir', GEP: 'address',
    'scf.for': 'loop-carried-values', iter_args: 'loop-carried-values', 'kv cache': 'cache',
    'Definite Assignment': 'fallthrough', 'SSA 支配': 'dominance', 'CFG': 'expressions',
    SSA: 'ssa', 闭包: 'closures', 自由变量: 'binding', 按值调用: 'application', 递归绑定: 'recursion', 'LL（1）': 'prediction', '使用者': 'values',
    语法分析: 'prediction', 大步语义: 'judgments', 小步语义: 'steps', 求值上下文: 'steps', 卡住: 'outcomes', 栈机: 'expressions', '移入/归约': 'lookahead',
    'kv_cache': 'cache', BlockArgument: 'ir-model',
    IRMapping: 'clone', PatternBenefit: 'limits', 'SSA 使用链': 'uses', Newman: 'confluence',
  })) {
    const hits = find(query)
    assert(hits[0]?.link.endsWith('/' + file + '.html'), query)
    assert.equal(new Set(hits.map(m => m.link)).size, hits.length)
  }
  assert(find('kv cache').some(m => m.link.endsWith('/workloads/decoder/generation.html')))
  assert.equal(find('LALR')[0].sections[0].id, '合并以后才有的冲突')
  assert.equal(find('iter_args')[0].sections[0].id, '同一个数在程序中的四个位置')
  assert(find('LR(1)')[0].sections.some(s => s.text.startsWith('LR(1)')))
  assert(find('使用者').some(m => m.link.endsWith('/ir-model.html') && m.sections.length))
  assert(find('抽象语法树')[0].link.endsWith('/source-to-function.html'))
  assert(find('语法分析').some(m => m.link.endsWith('/handles.html')))
  assert(find('左结合').some(m => m.link.endsWith('/binding-power.html')))
  assert(!find('支配树').some(m => m.link.endsWith('/control-flow/dominance.html')))
  assert.equal(find('只交回 y').length, 0) // a Python comment, not an outline entry
  const analyses = catalog.filter(c => c.slug === 'program-analysis')
  for (const [term, path] of Object.entries({
    收集语义: 'states/collect', 必求值表达式: 'flow/expressions', 预期表达式: 'flow/expressions', 乘积格: 'order/product',
    工作队列: 'fixed/worklist', 不可行路径: 'paths/feasibility', 分配律: 'paths/distributivity',
    'Floyd-Warshall': 'relations/closure', 'Knaster-Tarski': 'fixed/existence', 不动点定理: 'fixed/existence',
    'Galois connection': 'abstraction/cover', '归纳上界': 'intervals/comparison',
    'Galois 连接': 'abstraction/cover', 归纳不变式: 'invariants/induction', 循环不变式: 'intervals/loop', 拓宽: 'intervals/widening',
    约化积: 'strides/reduction', 负环: 'relations/closure', 最短路: 'relations/closure', 轨迹分区: 'partition/history', KnownBits: 'machine/masks',
    稀疏分析: 'sparse/projection', SCCP: 'conditional/system', 边支配: 'predicates/edge-dominance',
    ADCE: 'control/marking', 控制依赖: 'control/dependence', GVN: 'numbering/dominance',
    内存版本: 'numbering/memory', Herbrand: 'numbering/herbrand',
    部分冗余消除: 'placement/checked', 延迟代码移动: 'placement/earliest', SSAPRE: 'placement/rename',
    循环预头: 'motion/natural', 投机执行: 'motion/safety', 归纳变量消除: 'induction/elimination',
    强度削弱: 'induction/strength', 循环不变代码外提: 'motion/natural', 稀疏部分冗余消除: 'placement/rename',
    别名分析: 'locations/bytes', Andersen: 'inclusion/rules', Steensgaard: 'unification/targets',
    条件合一: 'unification/conditional', 强更新: 'heap/strong', 逃逸分析: 'heap/escape',
    跨调用活跃性: 'placement/optimality', 次序无关性: 'unification/order', 流敏感指针分析: 'heap/flow',
    MemorySSA: 'memory-ssa/versions', 'Mod/Ref': 'memory-ssa/effects', DSE: 'accesses/dead',
    存储转发: 'accesses/forward', 索引复用: 'accesses/gather',
    调用图: 'summaries/indirect', 效果摘要: 'summaries/effects', 调用串: 'contexts/strings',
    可实现路径: 'contexts/balanced', IFDS: 'ifds/facts', 零事实: 'ifds/exploded',
    制表算法: 'ifds/tabulation', IDE: 'ifds/ide', 函数特化: 'specialization/clone',
    间接调用提升: 'specialization/promotion', 去优化: 'specialization/deopt',
    按需分析: 'demand/query', 按需查询: 'demand/query', 按需强更新: 'demand/supa', 依赖闭包: 'demand/closure', SUPA: 'demand/supa',
    增量数据流: 'incremental/stale', 增量求解: 'incremental/stale', 强连通分量: 'incremental/components', IncIDFA: 'incremental/incidfa',
    反例引导: 'synthesis/counterexamples', 部分积: 'synthesis/products', NiceToMeetYou: 'synthesis/research',
    合流点: 'join/paths', DataFlowSolver: 'join/mlir', AxisInfo: 'join/groups', 形状谓词: 'join/shapes', 索引复用: 'gather/alias',
    范围检查消除: 'gather/range', 差分执行: 'gather/replay', 访存向量化: 'gather/width',
    数组越界检查: 'research/abcd', ABCD: 'research/abcd', 结课研究: 'research/practice',
  })) {
    const hits = filterDirectory(analyses, term).flatMap(([, courses]) => courses.flatMap(c => c.matches))
    assert(hits.some(m => m.link.endsWith('/' + path + '.html')), term)
  }
  const tensors = catalog.filter(c => c.slug === 'tensor-algebra')
  for (const [term, path] of Object.entries({
    等价关系: 'combine/state', 求和顺序: 'semiring/associative', 对偶空间: 'dual/coefficients',
    度统计: 'eliminate/estimate', 混合测量: 'reconstruction/measurement',
    读取矩阵: 'linear/', 对偶映射: 'dual/', 加权内积: 'adjoint/',
    最小二乘: 'reconstruction/', 转置卷积: 'windows/transpose',
    半环: 'semiring/', 最短路: 'semiring/walks', 稀疏: 'support/', 图拉普拉斯: 'signals/',
    省略号: 'indices/', Linalg: 'contract/', 变量消元: 'eliminate/',
    泛性质: 'product/', Kronecker: 'pair/', 展开秩: 'rank/',
  })) {
    assert(directReadings(tensors, term).some(r => r.link.includes('/' + path)), term)
  }
  const principles = catalog.filter(c => c.slug === 'compilation-principles')
  for (const [term, lesson] of Object.entries({
    rank: 'domain', 张量的阶: 'domain', 循环分块: 'tile-domain', 重计算: 'two-passes', matmul: 'lowering',
    虚拟张量: 'virtual-concat', 峰值空间: 'peak-memory', 任务偏序: 'task-order',
    编译流程: 'generate', 内存规划: 'arena', 内存复用: 'arena', 数据竞争: 'parallel-updates',
    自动微分: 'matrix-gradients',
    盈亏平衡: 'break-even', 重编译代价: 'version-cache', Roofline: 'resource-bounds',
    激活检查点: 'checkpoint', 重算调度: 'rematerialization', 排他前缀: 'exclusive-prefix',
    并行前缀和: 'tree-scan', 借用期限: 'selection-storage', 多批筛选: 'delivery-project',
  })) {
    assert(directReadings(principles, term)[0]?.link.includes('/' + lesson + '.html'), term)
  }
  // A course with two title hits and a weaker third hit precedes this course.
  const readings = directReadings(catalog, '重计算')
  assert.equal(readings.length, 3)
  assert(readings.some(r => r.link.includes('/two-passes.html#')))
  assert(!('sections' in library.catalog[0].lessons[0]))
  assert.deepEqual(filterDirectory(catalog, '  ').flatMap(([, c]) => c.map(x => x.slug)), catalog.map(x => x.slug))
})

test('language-model concepts can be found at the section that explains them', () => {
  const catalog = buildDirectory(md, docs, readBook(docs)).filter(c => c.slug === 'language-models')
  for (const [lesson, queries] of Object.entries({
    probability: ['加一平滑', '终止', '链式分解'],
    bpe: ['合并优先级', '预切分', '边缘概率'],
    'teacher-forcing': ['教师强制', '因果遮挡', '交叉熵', '标签移位'],
    packing: ['文档边界', '位置编号', '有效目标', '损失权重'],
    embeddings: ['经验条件熵', '词表投影', 'softmax'],
    tying: ['权重绑定', '中心差分', '梯度下降'],
    paths: ['因果卷积', '感受野', '因果解码器'], lookup: ['查询', '加权平均', '分数的梯度', '查表'],
    scores: ['方差', '分数差', '因果掩码', '全掩码'], heads: ['合头', '输出投影'],
    position: ['RoPE', '相对偏置', '部分旋转'], residual: ['RMSNorm', 'Pre-LN'],
    ffn: ['SwiGLU', '注意力输出门', '零值候选'], decoder: ['参数形状', '残差更新'],
    retrieval: ['直接读取', '相对偏好', '替换'], llama: ['Llama', '通道配对', '词表分数'],
    prediction: ['末端归一化', '输入端'], encoder: ['遮盖预测', '双向'],
    cross: ['交叉注意力', '改动源句', '完整结构'],
    training: ['标签错位', '梯度更新'], coverage: ['训练覆盖', '归纳偏置', '验证泄漏'],
    likelihood: ['条件似然', '困惑度', '每词元'], windows: ['滑动计分', '位置编号', '分词器'],
    sampling: ['祖先采样', '温度', 'Top-p'], beam: ['束搜索', '长度偏置', '提前停止'],
    cache: ['增量前向', '缓存失效', '预填充'], mask: ['因果掩码', 'SDPA', '位置编号'],
    truncation: ['跨块梯度', '中心差分'], recompute: ['激活重算', '反向传播', '四条路径'],
    verification: ['损失屏蔽', '权重绑定', '切分点', '指令'], groups: ['分组', '查询', 'MHA'],
    merge: ['组内平均', 'MQA', '合并后'], blueprint: ['Qwen2', '滑动窗口', '0.5B'],
    budget: ['持久保存', '读流量', '解码'], weights: ['交换两个编号', 'QKV', '文件中'],
    parity: ['键偏置', '分块', '贪心选择'], continuation: ['分词边界', 'generate', '停止'],
    project: ['自己的网络', '移植一份权重'], information: ['交叉熵分成三项', '信息损失'],
    records: ['读出层', '累加状态'], cities: ['交换两个地名', '中间表示'], state: ['跨层共享', '参数表'],
    extension: ['位置插值', 'YaRN'], window: ['感受野', '全局层'],
    latent: ['低秩表示', 'GQA'], absorb: ['权重吸收', '位置相关'], lite: ['真实权重', '归约'],
    selection: ['索引器', '稀疏模式'], teacher: ['稠密预热', '梯度'],
    pool: ['重叠分组', '通道'], visibility: ['可见时刻', '归一化'],
    sharing: ['信息路径', '共享'], reuse: ['候选块', '上限'],
    kernel: ['核特征', '复杂度'], softmax: ['在线 Softmax', '随机特征'],
    response: ['脉冲', '初始状态'], steps: ['保留率', '半衰期'],
    realization: ['Hankel', '内部坐标'], structured: ['投影', 'S4'],
    mamba: ['短卷积', '写入向量'], duality: ['下三角矩阵', '秩'], blocks: ['块内输出', '块间递推'],
    interpolation: ['最小二乘', '键值表'], delta: ['平方误差', '稳定性'], gated: ['旧状态', '递推核心'],
    scan: ['复合', '前缀'], triangular: ['求解', '预测'], boundary: ['反向传播', '撤销'],
    hybrid: ['层表', '输出门'], account: ['常规 KV', '乘法'],
    append: ['读取历史', '后继输入'], fork: ['截短', '重放'],
    router: ['路由器', 'SwiGLU'], gradient: ['混合权重', '有限差分'], learning: ['路由矩阵', '归一化顺序'],
    granularity: ['激活宽度', '共享专家'], capacity: ['溢出', '转发'], balance: ['辅助损失', '选择偏置'],
    specialization: ['样本', '负载'], propagation: ['地名', '入口状态'],
    address: ['后缀', '冲突'], memory: ['Sigmoid', '短卷积'],
    credit: ['末行损失', '梯度'], allocation: ['外部资料', '计算预算'],
    qwen: ['层表', '共享门'], nemotron: ['共享专家', '升维'],
    intervention: ['名单', '替换'], payload: ['零空间', '分发'],
    streams: ['恒等路径', '矩阵乘积'], stability: ['列和约束', '放大梯度'], sinkhorn: ['归一化', '读取系数'],
    attnres: ['固定的查询', '位置选择'], partition: ['块内', '逐层访问'], twophase: ['计算顺序', '存储'],
    targets: ['边缘分布', '理论下限'], module: ['因果注意力', '辅助损失'], draft: ['草稿', '概率质量'],
    objective: ['遮盖率', '似然上界'], reverse: ['保留概率', '候选置信度'], refresh: ['键值', '工作量'],
    coordinates: ['像素块', '交错 M-RoPE'], fusion: ['视觉特征', '像素重排'],
    supervision: ['视觉位置', '固定图片'], audio: ['帧移', '残差向量量化'],
    omni: ['时间轴', 'Talker'], waveform: ['分块解码', '第一包'], duplex: ['边听边说', '打断'],
  })) {
    for (const query of queries) {
      const hits = filterDirectory(catalog, query).flatMap(([, courses]) => courses.flatMap(c => c.matches))
      const hit = hits.find(m => m.link.endsWith('/' + lesson + '.html'))
      assert(hit?.sections.some(s => s.id && s.text.includes(query)), query)
    }
  }
})

test('inference queries lead to the teaching section, including common Chinese names', () => {
  const course = buildDirectory(md, docs, readBook(docs)).filter(c => c.slug === 'inference-systems')
  const find = q => filterDirectory(course, q).flatMap(([, cs]) => cs.flatMap(c => c.matches))
  for (const [lesson, terms] of Object.entries({
    'first-token': ['流式输出缓冲'],
    scores: ['条件对数概率', '并行计分'],
    progress: ['Prefill', 'KV 长度'], replay: ['末位重算', '重新分词'],
    batch: ['批内行号', '分段因果注意力'], routing: ['输出索引', '跨请求串读'],
    positions: ['RoPE', '位置错位'], projection: ['显存峰值', '按需投影'],
    turns: ['迭代级调度', '选择性组批', '请求表'],
    delivery: ['请求取消', '重复交付', '事件记录'],
    latency: ['首词延迟', 'TTFT', '流式输出', 'ITL', 'TPOT'],
    vllm: ['分块 Prefill', '累计返回']
  })) {
    for (const term of terms) {
      const hit = find(term).find(m => m.link.endsWith('/requests/' + lesson + '.html'))
      assert(hit?.sections.some(s => s.id && s.text.includes(term)), term)
    }
  }
  for (const [term, lesson] of Object.entries({
    位置编号: 'positions', 请求取消: 'delivery', 输出索引: 'routing', 词表投影: 'projection'
  })) assert(find(term)[0]?.link.endsWith('/requests/' + lesson + '.html'), term)
  for (const [lesson, terms] of Object.entries({
    work: ['FLOPs', '有效配对'], traffic: ['中间激活', '激活参数'],
    batching: ['批内填充', '权重读量'], roofline: ['算术强度', '机器平衡点'],
    forward: ['整段重算', 'CUDA Event'], timing: ['CUDA Graph', '样本波动'],
    mixing: ['分块预填充'], state: ['MLA', 'GQA'], memory: ['权重共享', '分配器'],
    admission: ['尾页', '可驻留请求数']
  })) {
    for (const term of terms) {
      const hit = find(term).find(m => m.link.endsWith('/performance/' + lesson + '.html'))
      assert(hit?.sections.some(s => s.id && s.text.includes(term)), term)
    }
  }
  for (const [lesson, term] of Object.entries({
    allocation: '外部碎片', table: '物理页', visible: '因果掩码', merge: '归约',
    pool: '提交与撤销', indexing: '压缩前缀树', ownership: '引用计数', optimum: '最小代价',
    device: 'FlashInfer', identity: '前缀缓存', fork: '共享尾页', policy: '驱逐', lifetime: '取消'
  })) {
    const hit = find(term).find(m => m.link.endsWith('/pages/' + lesson + '.html'))
    assert(hit?.sections.some(s => s.id && s.text.includes(term)), term)
  }
  for (const [lesson, term] of Object.entries({
    members: '迭代级调度', packing: '选择性批处理', budgets: '页预算',
    mixed: 'Sarathi-Serve', safety: '停滞', engine: '活锁', load: '实际发出'
  })) {
    const hit = find(term).find(m => m.link.endsWith('/schedule/' + lesson + '.html'))
    assert(hit?.sections.some(s => s.id && s.text.includes(term)), term)
  }
  for (const [lesson, term] of Object.entries({
    flow: '流时间', classic: 'SRPT', length: '剩余长度', bound: '持续积压', locality: '截止时间',
    accounting: '逻辑输入', 'mixed-cost': '直方图', executor: '有效长度', simulation: '同时到达', timing: '回归',
    experts: '首层路由', layers: '边界激活', partition: '最长停顿', calibration: '校准', divergence: '抢占', comparison: '代码窗口'
  })) {
    const hit = find(term).find(m => m.link.endsWith('/online/' + lesson + '.html'))
    assert(hit?.sections.some(s => s.id && s.text.includes(term)), term)
  }
})

test('course footers follow the numbered chapters across directories and stop at the end', () => {
  const plans = ['mlir', 'triton'].map(name => 'notes/compile/' + name + '/chapter_plan.md')
  const nav = buildReadingOrder(md, docs, plans)
  const visited = new Set()
  for (const plan of plans) {
    let previous = false
    let page = plan
    while (page) {
      assert(!visited.has(page), 'cycle or shared page: ' + page)
      visited.add(page)
      const { prev, next } = nav.get(page)
      assert.equal(prev && prev.link, previous)
      previous = '/' + page
      page = next && next.link.slice(1)
    }
  }
  assert.equal(visited.size, nav.size)
  const next = page => nav.get('notes/compile/' + page + '.md').next
  assert.equal(next('mlir/chapter_plan').link, '/notes/compile/mlir/core/effects.md')
  assert(!nav.has('book/courses/mlir/representation/from-tree.md'))
  assert.equal(next('mlir/guides/inspecting_ir').link, '/notes/compile/mlir/compiler/transforms/index.md')
  assert.equal(next('mlir/tutorials/first_pass').link, '/notes/compile/mlir/compiler/ir_definition/dialect_basics.md')
  assert.equal(next('mlir/compiler/ir_definition/assembly_format').link, '/notes/compile/mlir/compiler/conversion/operation_conversion.md')
  assert.equal(next('mlir/compiler/conversion/type_conversion').link, '/notes/compile/mlir/tutorials/pipelines/overview.md')
  assert.equal(next('mlir/dialects/affine/domains').link, '/notes/compile/mlir/dialects/affine/loops_analysis.md')
  assert.equal(next('triton/semantics/addresses_masks').link, '/notes/compile/triton/design/algorithm_boundaries.md')
  assert(!nav.has('notes/compile/mlir/tutorials/pipelines/frontend.md'))
  assert(!nav.has('notes/compile/triton/guides/validation.md'))
})

test('only reading entries set footers and invalid chapters identify their source', t => {
  const root = mkdtempSync(join(tmpdir(), 'chapter-plan-'))
  t.after(() => rmSync(root, { recursive: true }))
  mkdirSync(join(root, 'course'))
  writeFileSync(join(root, 'course/a.md'), '# A')
  const build = text => {
    writeFileSync(join(root, 'course/plan.md'), text)
    return buildReadingOrder(md, root, ['course/plan.md'])
  }
  const order = build('1. [A](./a.md) [Optional](./extra.md)\n\n~~~\n1. [A](./a.md)\n~~~')
  assert.equal(order.size, 2)
  assert.equal(order.get('course/a.md').next, false)
  assert.throws(() => build('1. [A](./a)\n2. [A](./a.md)'), /plan.md:2 重复章节/)
  assert.throws(() => build('1. [Missing](./missing.md)'), /plan.md:1 找不到章节/)
  assert.throws(() => build('1. [Other](./../other.md)'), /plan.md:1 请链接本课程/)
  assert.throws(() => build('1. Missing link'), /plan.md:1 编号条目缺少/)
  assert.throws(() => build('[Optional](./a.md)'), /未找到顺读章节/)
})

test('chapter numbers stay distinct from article order and supplementary material', () => {
  const { pages, sidebar } = readBook(docs)
  const order = (slug, names) => {
    const dir = 'book/courses/' + slug + '/'
    const urls = ['/' + dir, ...names.map(n => '/' + dir + n + '.html')]
    const linksOf = node => node.link ? [node.link] : node.items.flatMap(linksOf)
    const links = sidebar['/' + dir].flatMap(linksOf)
    const articles = ['index', ...names].map(name => pages.get(dir + name + '.md'))
    for (const [i, page] of articles.entries()) {
      assert.equal(links[i], urls[i])
      assert.equal(links.filter(link => link === urls[i]).length, 1)
      assert.equal(page.prev && page.prev.link, urls[i - 1] ?? false)
      assert.equal(page.next && page.next.link, urls[i + 1] ?? false)
    }
    return articles.slice(1)
  }
  order('inference-systems', [
    'first-token', 'scores', 'progress', 'replay', 'batch', 'routing', 'positions',
    'projection', 'turns', 'delivery', 'latency', 'vllm'
  ].map(n => 'requests/' + n).concat(
    ['work', 'traffic', 'batching', 'roofline', 'forward', 'timing', 'mixing', 'state', 'memory', 'admission']
      .map(n => 'performance/' + n),
    ['allocation', 'table', 'pool', 'visible', 'merge', 'device', 'latency', 'identity', 'indexing', 'reuse',
     'fork', 'ownership', 'corruption', 'policy', 'optimum', 'tiers', 'lifetime'].map(n => 'pages/' + n),
    ['members', 'packing', 'budgets', 'admit', 'chunks', 'mixed', 'interrupt', 'preempt',
     'five', 'safety', 'engine', 'recovery', 'cancel', 'load'].map(n => 'schedule/' + n),
    ['flow', 'classic', 'length', 'arrival', 'restart', 'service', 'bound', 'accounting', 'locality',
     'experts', 'mixed-cost', 'layers', 'executor', 'partition', 'reschedule', 'simulation', 'timing',
     'calibration', 'divergence', 'comparison'].map(n => 'online/' + n),
    ['error', 'groups', 'budget', 'pulse', 'bounds', 'mass', 'access', 'retrieval', 'cost',
     'absorption', 'split', 'tiling'].map(n => 'state/' + n),
    ['targets', 'sources', 'intervals', 'state', 'partial', 'probe', 'common', 'meet', 'lookup',
     'placement', 'dp', 'hull', 'output', 'drift', 'time', 'suffix', 'anchors'].map(n => 'recovery/' + n),
    ['dependencies', 'placeholder', 'cancel', 'orders', 'streams', 'invariance',
     'draws', 'replay', 'observations', 'audit'].map(n => 'inflight/' + n),
    ['filters', 'sensitivity', 'testing', 'beam', 'stopping', 'branches', 'automaton',
     'fields', 'stack', 'parser', 'masks', 'condition', 'paths', 'spellings'].map(n => 'decoding/' + n),
    ['overlap', 'sequence', 'rows', 'sampling', 'commit', 'session', 'hybrid', 'mask', 'siblings',
     'draft', 'tokens', 'heads', 'mtp', 'coverage', 'coupling', 'progress', 'device', 'prefix',
     'allocation', 'joint', 'adaptive', 'deepinfer'].map(n => 'speculation/' + n),
    ['hit', 'rank', 'samples', 'verifiers', 'beam', 'storage', 'process', 'odds', 'drift', 'budget', 'stopping', 'holdout',
     'deadline', 'tasks', 'boundary', 'resume', 'receipts'].map(n => 'quality/' + n),
    ['case', 'capacity', 'measure', 'split', 'routing', 'embedding', 'vision', 'denoise',
     'delivery'].map(n => 'transfer/' + n)))
  const lm = order('language-models',
    ['probability', 'bpe', 'teacher-forcing', 'packing', 'embeddings', 'tying'].map(n => 'text/' + n)
      .concat(['paths', 'lookup', 'scores', 'heads', 'position', 'residual', 'ffn', 'decoder',
        'prediction', 'retrieval', 'llama', 'encoder', 'cross'].map(n => 'transformer/' + n))
      .concat(['training', 'coverage', 'likelihood', 'windows', 'sampling', 'beam',
        'cache', 'mask', 'truncation', 'recompute', 'verification'].map(n => 'generation/' + n))
      .concat(['groups', 'merge', 'blueprint', 'budget', 'weights', 'parity', 'continuation', 'project'].map(n => 'checkpoint/' + n))
      .concat(['extension', 'window', 'information', 'latent', 'absorb', 'lite', 'selection', 'teacher',
        'pool', 'visibility', 'sharing', 'reuse'].map(n => 'history/' + n))
      .concat(['kernel', 'softmax', 'response', 'realization', 'steps', 'structured', 'mamba', 'duality', 'blocks', 'delta', 'interpolation', 'gated',
        'scan', 'triangular', 'boundary', 'records', 'hybrid', 'account', 'append', 'fork', 'cities'].map(n => 'recurrence/' + n))
      .concat(['router', 'gradient', 'learning', 'granularity', 'capacity', 'balance', 'specialization', 'address',
        'memory', 'credit', 'allocation', 'qwen', 'nemotron', 'propagation', 'intervention', 'payload'].map(n => 'experts/' + n))
      .concat(['streams', 'stability', 'sinkhorn', 'attnres', 'partition', 'twophase', 'state'].map(n => 'depth/' + n))
      .concat(['targets', 'module', 'draft', 'objective', 'reverse', 'refresh'].map(n => 'prediction/' + n))
      .concat(['coordinates', 'fusion', 'supervision', 'audio', 'omni', 'waveform', 'duplex'].map(n => 'multimodal/' + n))
      .concat(['ced', 'banks', 'boundary', 'generate', 'append', 'restore', 'replay'].map(n => 'deepseek/' + n))
      .concat(['cost', 'allocation', 'holdout', 'reach', 'ablation', 'shortcut', 'heads', 'case', 'shares', 'chunk', 'transfer'].map(n => 'research/' + n)))
  assert.deepEqual(lm.map(p => p.entry.text.split('　')[0]),
    ['第 1 章', '第 2 章', '第 3 章 · 1', '第 3 章 · 2', '第 4 章 · 1', '第 4 章 · 2',
     '第 5 章 · 1', '第 5 章 · 2', '第 6 章 · 1', '第 6 章 · 2', '第 7 章',
     '第 8 章 · 1', '第 8 章 · 2', '第 9 章 · 1', '第 9 章 · 2', '第 9 章 · 3', '第 9 章 · 4', '第 10 章 · 1', '第 10 章 · 2',
     '第 11 章 · 1', '第 11 章 · 2', '第 12 章 · 1', '第 12 章 · 2', '第 13 章 · 1',
     '第 13 章 · 2', '第 14 章 · 1', '第 14 章 · 2', '第 15 章 · 1', '第 15 章 · 2', '第 15 章 · 3',
     '第 16 章 · 1', '第 16 章 · 2', '第 17 章 · 1', '第 17 章 · 2',
     '第 18 章 · 1', '第 18 章 · 2', '第 18 章 · 3', '第 18 章 · 4',
     '第 19 章 · 1', '第 19 章 · 2', '第 19 章 · 3', '第 20 章 · 1', '第 20 章 · 2', '第 20 章 · 3',
     '第 21 章 · 1', '第 21 章 · 2', '第 22 章 · 1', '第 22 章 · 2', '第 23 章 · 1', '第 23 章 · 2',
     '第 24 章 · 1', '第 24 章 · 2',
     '第 25 章 · 1', '第 25 章 · 2', '第 25 章 · 3', '第 25 章 · 4',
     '第 26 章 · 1', '第 26 章 · 2', '第 26 章 · 3',
     '第 27 章 · 1', '第 27 章 · 2', '第 27 章 · 3',
     '第 28 章 · 1', '第 28 章 · 2', '第 28 章 · 3', '第 28 章 · 4',
     '第 29 章 · 1', '第 29 章 · 2', '第 29 章 · 3', '第 29 章 · 4', '第 29 章 · 5',
     '第 30 章 · 1', '第 30 章 · 2', '第 30 章 · 3',
     '第 31 章 · 1', '第 31 章 · 2', '第 31 章 · 3', '第 31 章 · 4',
     '第 32 章 · 1', '第 32 章 · 2', '第 32 章 · 3', '第 32 章 · 4',
     '第 33 章 · 1', '第 33 章 · 2', '第 33 章 · 3', '第 33 章 · 4', '第 33 章 · 5',
     '第 34 章 · 1', '第 34 章 · 2', '第 34 章 · 3',
     '第 35 章 · 1', '第 35 章 · 2', '第 35 章 · 3', '第 35 章 · 4',
     '第 36 章 · 1', '第 36 章 · 2', '第 36 章 · 3',
     '第 37 章 · 1', '第 37 章 · 2', '第 37 章 · 3',
     '第 38 章 · 1', '第 38 章 · 2', '第 38 章 · 3',
     '第 39 章',
     '第 40 章 · 1', '第 40 章 · 2', '第 40 章 · 3',
     '第 41 章 · 1', '第 41 章 · 2', '第 41 章 · 3',
     '第 42 章 · 1', '第 42 章 · 2', '第 42 章 · 3', '第 42 章 · 4',
     '第 43 章 · 1', '第 43 章 · 2', '第 43 章 · 3',
     '第 44 章 · 1', '第 44 章 · 2', '第 44 章 · 3', '第 44 章 · 4',
     '第 45 章 · 1', '第 45 章 · 2', '第 45 章 · 3', '第 45 章 · 4'])
  const core = order('traditional-compiler', ['frontend/source-to-function',
    'frontend/tokens', 'frontend/automata', 'frontend/scanner',
    'frontend/prediction', 'frontend/descent', 'frontend/binding-power', 'frontend/diagnostics',
    'frontend/handles', 'frontend/lr-table', 'frontend/viable-prefix', 'frontend/lookahead', 'frontend/lr-errors',
    'frontend/names-and-types', 'frontend/function-signatures', 'frontend/typing',
    'frontend/places', 'frontend/conversions', 'frontend/fallthrough',
    'control-flow/expressions', 'control-flow/from-tree', 'control-flow/calls', 'control-flow/ssa',
    'control-flow/dominance', 'control-flow/loop-ssa',
    'storage/views', 'storage/address', 'storage/store', 'storage/loads', 'project/first-compiler',
    'construction/reaching', 'construction/liveness', 'construction/fixed-point',
    'construction/dominators', 'construction/frontier',
    'construction/placement', 'construction/rename', 'construction/verify',
    'construction/edge-live', 'construction/copies',
    'construction/sealed', 'construction/promotion',
    'optimization/constants', 'optimization/conditional', 'optimization/prune', 'optimization/cse', 'optimization/dead',
    'optimization/forwarding', 'optimization/stores', 'optimization/summaries', 'optimization/memory-ssa',
    'optimization/licm', 'optimization/dependences', 'optimization/tiling', 'optimization/vectorization',
    'optimization/ordering', 'optimization/invalidation', 'optimization/diagnosis',
    'optimization/reduction', 'optimization/cost', 'project/optimizer',
    'backend/calls', 'backend/abi', 'backend/hand',
    'backend/selection', 'backend/cover', 'backend/schedule',
    'backend/edges', 'backend/parallel',
    'backend/conflicts', 'backend/scan', 'backend/color',
    'backend/frame', 'backend/moves', 'backend/errors',
    'backend/object', 'backend/load', 'backend/diagnose',
    'project/delivery'])
  assert.deepEqual(core.map(p => p.entry.text.split('　')[0]),
    ['第 1 章', '第 2 章 · 1', '第 2 章 · 2', '第 2 章 · 3',
     '第 3 章 · 1', '第 3 章 · 2', '第 3 章 · 3', '第 3 章 · 4',
     '第 4 章 · 1', '第 4 章 · 2', '第 4 章 · 3', '第 4 章 · 4', '第 4 章 · 5',
     '第 5 章 · 1', '第 5 章 · 2', '第 5 章 · 3', '第 5 章 · 4', '第 5 章 · 5', '第 5 章 · 6',
     '第 6 章 · 1', '第 6 章 · 2', '第 6 章 · 3', '第 7 章 · 1', '第 7 章 · 2', '第 7 章 · 3',
     '第 8 章 · 1', '第 8 章 · 2', '第 8 章 · 3', '第 8 章 · 4', '阶段实践一',
     '第 9 章 · 1', '第 9 章 · 2', '第 9 章 · 3',
     '第 10 章 · 1', '第 10 章 · 2',
     '第 11 章 · 1', '第 11 章 · 2', '第 11 章 · 3',
     '第 12 章 · 1', '第 12 章 · 2',
     '第 13 章 · 1', '第 13 章 · 2',
     '第 14 章 · 1', '第 14 章 · 2', '第 14 章 · 3', '第 14 章 · 4', '第 14 章 · 5',
     '第 15 章 · 1', '第 15 章 · 2', '第 15 章 · 3', '第 15 章 · 4',
     '第 16 章 · 1', '第 16 章 · 2', '第 16 章 · 3', '第 16 章 · 4',
     '第 17 章 · 1', '第 17 章 · 2', '第 17 章 · 3', '第 17 章 · 4', '第 17 章 · 5', '阶段实践二',
     '第 18 章 · 1', '第 18 章 · 2', '第 18 章 · 3',
     '第 19 章 · 1', '第 19 章 · 2', '第 19 章 · 3',
     '第 20 章 · 1', '第 20 章 · 2',
     '第 21 章 · 1', '第 21 章 · 2', '第 21 章 · 3',
     '第 22 章 · 1', '第 22 章 · 2', '第 22 章 · 3',
     '第 23 章 · 1', '第 23 章 · 2', '第 23 章 · 3',
     '阶段实践三'])
  order('mlir', [
    'representation/representations', 'representation/ir-model', 'representation/building-ir',
    'representation/values-ssa', 'representation/region-results', 'representation/loop-carried-values',
    'representation/symbols', 'representation/from-tree', 'representation/structured', 'representation/source-to-cpu',
    'rewriting/first-pass', 'rewriting/uses', 'rewriting/replace', 'rewriting/regression',
    'rewriting/move', 'rewriting/clone', 'rewriting/edges', 'rewriting/rename',
    'rewriting/effects', 'rewriting/dead', 'rewriting/speculation',
    'rewriting/pattern', 'rewriting/fold', 'rewriting/attribution',
    'rewriting/systems', 'rewriting/confluence', 'rewriting/worklist', 'rewriting/limits',
    'rewriting/pipeline', 'rewriting/invalidation', 'rewriting/diagnosis', 'rewriting/contracts', 'rewriting/practice',
    'dialect/clamp', 'dialect/registration', 'dialect/fields', 'dialect/verification',
    'dialect/segments', 'dialect/nested-groups', 'dialect/properties', 'dialect/assembly',
    'dialect/refinement', 'dialect/uniquing', 'dialect/array-storage', 'dialect/recursive-types',
    'dialect/scope', 'dialect/region-verifier', 'dialect/guarded',
    'dialect/traits', 'dialect/models', 'dialect/consumer', 'dialect/region-edges', 'dialect/model-lab',
    'dialect/inference', 'dialect/reification', 'dialect/witness', 'dialect/refinement-users',
    'dialect/sharing', 'dialect/drr', 'dialect/pdl', 'dialect/pattern-checks', 'dialect/practice',
    'analysis/dominance', 'analysis/liveness', 'analysis/alias', 'analysis/modref',
    'analysis/lattice', 'analysis/anchors', 'analysis/transfer', 'analysis/subscriptions', 'analysis/convergence',
    'analysis/edges', 'analysis/regions', 'analysis/carry', 'analysis/calls', 'analysis/contexts',
    'analysis/cse', 'analysis/read-cse', 'analysis/elimination', 'analysis/motion',
    'analysis/proof', 'analysis/minimum', 'analysis/precision', 'analysis/consumer', 'analysis/stale', 'analysis/lowering', 'analysis/practice',
    'conversion/target', 'conversion/pattern', 'conversion/modes',
    'conversion/range', 'conversion/rules', 'conversion/signature',
    'conversion/calls', 'conversion/edges', 'conversion/regions', 'conversion/index-width',
    'conversion/adaptor', 'conversion/material', 'conversion/casts', 'conversion/closure',
    'conversion/pieces', 'conversion/route', 'conversion/arity',
    'conversion/graph', 'conversion/rollback', 'conversion/trace',
    'conversion/relation', 'conversion/simulation', 'conversion/observer',
    'conversion/front', 'conversion/decision', 'conversion/library', 'conversion/delivery', 'conversion/events', 'conversion/practice',
    'structured/versions', 'structured/slices', 'structured/coverage', 'structured/reshape',
    'structured/generic', 'structured/bounds', 'structured/reduction', 'structured/iterators', 'structured/matmul', 'structured/import', 'structured/convolution',
    'structured/contract', 'structured/constraints', 'structured/split', 'structured/placement', 'structured/execution', 'structured/practice',
    'buffers/object', 'buffers/address', 'buffers/subviews', 'buffers/overlap',
    'buffers/reuse', 'buffers/versions', 'buffers/analysis', 'buffers/windows', 'buffers/copies',
    'buffers/model', 'buffers/interface', 'buffers/rewrite', 'buffers/order', 'buffers/unknown',
    'buffers/ownership', 'buffers/retain', 'buffers/branch', 'buffers/carry', 'buffers/returned',
    'buffers/loops', 'buffers/control', 'buffers/division', 'buffers/math', 'buffers/complex',
    'buffers/descriptor', 'buffers/gep', 'buffers/phi', 'buffers/translation',
    'buffers/abi', 'buffers/link', 'buffers/host', 'buffers/checks', 'buffers/practice',
    'scheduling/maps', 'scheduling/domains', 'scheduling/relations', 'scheduling/order', 'scheduling/query',
    'scheduling/demand', 'scheduling/contraction', 'scheduling/holes', 'scheduling/sharing',
    'scheduling/tiles', 'scheduling/interface', 'scheduling/model', 'scheduling/swap', 'scheduling/fusion',
    'scheduling/blocking', 'scheduling/repair', 'scheduling/parallel', 'scheduling/workers', 'scheduling/writeback',
    'scheduling/language', 'scheduling/scope', 'scheduling/lifetime', 'scheduling/producer',
    'scheduling/extension', 'scheduling/effects', 'scheduling/alternatives', 'scheduling/costs', 'scheduling/compare', 'scheduling/practice',
    'vectors/values', 'vectors/transfer', 'vectors/mask', 'vectors/bias', 'vectors/remainder',
    'vectors/products', 'vectors/contract', 'vectors/paths', 'vectors/selection', 'vectors/rounding', 'vectors/lowering',
    'vectors/controls', 'vectors/automatic', 'vectors/machine', 'vectors/bounds', 'vectors/measure', 'vectors/practice',
    'device/groups', 'device/parallel', 'device/forall', 'device/launch',
    'device/spaces', 'device/copies', 'device/transpose',
    'device/barrier', 'device/tokens', 'device/reuse', 'device/async-copy',
    'device/outlining', 'device/image', 'device/parameters', 'device/runtime', 'device/probe',
    'device/cube', 'device/capacity', 'device/flags', 'device/contracts', 'device/practice',
    'tools/failure', 'tools/trace', 'tools/reduction', 'tools/repair', 'tools/evidence',
    'tools/ownership', 'tools/transfer', 'tools/bindings', 'tools/drivers',
    'tools/format', 'tools/resources', 'tools/migration', 'tools/compatibility',
    'tools/registry', 'tools/plugins', 'tools/constraints', 'tools/consumers', 'tools/practice',
    'domains/broadcast', 'domains/maps', 'domains/dynamic', 'domains/axes', 'domains/exchange',
    'domains/grid', 'domains/channels', 'domains/casts', 'domains/rescale', 'domains/integer',
    'domains/levels', 'domains/matvec', 'domains/order', 'domains/merge',
    'domains/assembly', 'domains/absence', 'domains/practice',
    'research/representation', 'research/contracts', 'research/partition', 'research/layouts', 'research/pipelines', 'research/architecture',
    'research/questions', 'research/bounds', 'research/logic', 'research/refinement', 'research/models',
    'research/ablation', 'research/misses', 'research/dependence', 'research/cost', 'research/experiment',
    'research/windows',
    'kernels/softmax', 'kernels/decompose', 'kernels/lifetime', 'kernels/outputs', 'kernels/softmax-lab',
    'kernels/panel', 'kernels/microkernel', 'kernels/registers', 'kernels/layout', 'kernels/panel-lab',
    'kernels/scores', 'kernels/online', 'kernels/stream', 'kernels/precision', 'kernels/observable', 'kernels/papers', 'kernels/attention-lab',
  ])
  assert(!pages.has('notes/compile/mlir/core/effects.md'))
  order('program-analysis', [
    'states/points', 'states/collect', 'states/closure', 'states/origins',
    'flow/definitions', 'flow/liveness', 'flow/edges', 'flow/expressions', 'flow/futures',
    'order/joins', 'order/product', 'order/monotone',
    'fixed/existence', 'fixed/iteration', 'fixed/worklist', 'fixed/cost',
    'paths/correlation', 'paths/feasibility', 'paths/solutions', 'paths/distributivity', 'paths/limits', 'paths/practice',
    'abstraction/maps', 'abstraction/cover', 'abstraction/transfer', 'abstraction/compose',
    'invariants/edges', 'invariants/induction', 'invariants/checking', 'invariants/precision',
    'intervals/arithmetic', 'intervals/loop', 'intervals/widening', 'intervals/narrowing', 'intervals/comparison',
    'strides/congruences', 'strides/intersection', 'strides/reduction', 'strides/alignment',
    'relations/differences', 'relations/closure', 'relations/updates', 'relations/joins', 'relations/octagons', 'relations/hulls',
    'partition/shapes', 'partition/predicates', 'partition/history', 'partition/budget',
    'machine/words', 'machine/overflow', 'machine/masks', 'machine/carry', 'machine/products', 'machine/practice',
    'sparse/locations', 'sparse/projection', 'sparse/dependencies', 'sparse/cost',
    'conditional/system', 'conditional/backedge', 'conditional/events', 'conditional/rewrite', 'conditional/regions',
    'predicates/edge-dominance', 'predicates/filter', 'predicates/correlation', 'predicates/validity',
    'control/postdominance', 'control/dependence', 'control/marking', 'control/selection', 'control/redirection', 'control/nontermination',
    'numbering/congruence', 'numbering/dominance', 'numbering/representatives', 'numbering/memory', 'numbering/refinement', 'numbering/induction', 'numbering/herbrand', 'numbering/practice',
    'placement/checked', 'placement/critical', 'placement/boundaries', 'placement/earliest', 'placement/latest', 'placement/optimality', 'placement/loop-demand', 'placement/rename', 'placement/decisions',
    'motion/natural', 'motion/invariants', 'motion/safety', 'motion/loads', 'motion/maintenance',
    'induction/recurrences', 'induction/strength', 'induction/exits', 'induction/elimination', 'induction/cost', 'induction/practice',
    'locations/objects', 'locations/points-to', 'locations/bytes', 'locations/unknown',
    'inclusion/rules', 'inclusion/least', 'inclusion/replay', 'inclusion/cost', 'inclusion/cycles',
    'unification/targets', 'unification/conditional', 'unification/recursive', 'unification/complexity', 'unification/compare', 'unification/order',
    'heap/sensitivity', 'heap/strong', 'heap/recency', 'heap/escape', 'heap/flow',
    'memory-ssa/effects', 'memory-ssa/versions', 'memory-ssa/build', 'memory-ssa/clobber', 'memory-ssa/llvm',
    'accesses/forward', 'accesses/gather', 'accesses/hoist', 'accesses/dead', 'accesses/buffers', 'accesses/async',
    'summaries/effects', 'summaries/arguments', 'summaries/recursion', 'summaries/indirect', 'summaries/relations',
    'contexts/returns', 'contexts/balanced', 'contexts/strings', 'contexts/memo',
    'ifds/facts', 'ifds/exploded', 'ifds/sites', 'ifds/paths', 'ifds/tabulation', 'ifds/proof', 'ifds/cost', 'ifds/ide',
    'specialization/clone', 'specialization/profile', 'specialization/promotion', 'specialization/guards', 'specialization/deopt', 'specialization/practice',
    'demand/query', 'demand/closure', 'demand/cycles', 'demand/budget', 'demand/cost', 'demand/supa',
    'incremental/stale', 'incremental/region', 'incremental/components', 'incremental/edits', 'incremental/incidfa', 'incremental/widening',
    'synthesis/specification', 'synthesis/language', 'synthesis/counterexamples', 'synthesis/selection', 'synthesis/suffix', 'synthesis/products', 'synthesis/monotonicity', 'synthesis/research',
    'join/paths', 'join/parity', 'join/iteration', 'join/mlir', 'join/minimum', 'join/shapes', 'join/groups',
    'gather/observations', 'gather/range', 'gather/alias', 'gather/lowering', 'gather/revision', 'gather/replay', 'gather/width',
    'research/question', 'research/opportunities', 'research/transfer', 'research/cost', 'research/abcd', 'research/framework', 'research/practice',
  ])
  order('tensor-algebra', [
    'axes/roles', 'axes/domain', 'axes/empty',
    'reindex/compose', 'reindex/fibres', 'reindex/ordinal', 'reindex/broadcast',
    'indirect/gather', 'indirect/bounds', 'indirect/windows', 'indirect/scatter',
    'reduce/terms', 'reduce/segments', 'reduce/group', 'reduce/winner',
    'combine/summary', 'combine/state', 'combine/regroup', 'combine/differences', 'combine/queries', 'combine/bags',
    'linear/differences', 'linear/columns', 'linear/recover',
    'dual/coefficients', 'dual/constraints', 'dual/basis',
    'adjoint/pairing', 'adjoint/operator', 'adjoint/composition', 'adjoint/complex',
    'reconstruction/rank', 'reconstruction/sum', 'reconstruction/fit', 'reconstruction/project', 'reconstruction/measurement',
    'windows/coverage', 'windows/fold', 'windows/correlation', 'windows/transpose', 'windows/bilinear', 'windows/separable',
    'product/pairs', 'product/universal', 'product/canonical',
    'pair/operators', 'pair/composition', 'pair/trace', 'pair/kronecker',
    'rank/matrix', 'rank/unfold', 'rank/border', 'rank/separate', 'rank/bilinear', 'rank/certificate',
    'indices/notation', 'indices/diagonal', 'indices/batch', 'indices/library',
    'contract/reads', 'contract/loops', 'contract/pullback', 'contract/repeat',
    'eliminate/loss', 'eliminate/boundary', 'eliminate/chain', 'eliminate/galley', 'eliminate/estimate',
    'semiring/walks', 'semiring/laws', 'semiring/associative', 'semiring/powers',
    'support/pattern', 'support/records', 'support/exceptional', 'support/mixed', 'support/practice',
    'signals/differences', 'signals/divergence', 'signals/energy', 'signals/channels', 'signals/synthesis', 'signals/project'
  ])
  order('compilation-principles', [
    'layer', 'generate', 'contract', 'calls',
    'values', 'sharing', 'schedule', 'order',
    'record', 'guards', 'capture', 'resume',
    'domain', 'indexing', 'reduction', 'row-maximum', 'argmax',
    'shape-rules', 'broadcast', 'symbolic', 'mask-shape',
    'precision', 'rounding', 'shift', 'trees', 'numerical-contract',
    'facts', 'join', 'interference', 'alias-llvm', 'prove-shift',
    'pattern', 'fx-rewrite', 'sharing-results', 'rewrite-order', 'rank-proof',
    'boundary', 'contraction', 'fusion-choices', 'extract', 'fused-loops',
    'lowering', 'addmm', 'reduction-loop', 'tensor-block',
    'tile-domain', 'tile-order', 'split-reduction', 'parallel-updates', 'row-join',
    'producer-placement', 'two-passes', 'output-space', 'grouped-recompute', 'matrix-paths',
    'addresses', 'view-composition', 'overlap', 'compact-layout', 'virtual-concat',
    'in-place', 'write-rights', 'bufferization', 'peak-memory', 'arena',
    'entry', 'return-path', 'task-order', 'cuda-events', 'pipeline-space',
    'specialization', 'ordered-guards', 'window-versions', 'version-trace', 'graph-plan', 'native-dispatch',
    'source-cost', 'resource-bounds', 'cpu-comparison', 'machine-loop',
    'break-even', 'version-cache', 'materialize',
    'weights', 'state-transition', 'training-step', 'matrix-gradients', 'checkpoint', 'rematerialization',
    'stable-selection', 'exclusive-prefix', 'tree-scan', 'selection-storage',
    'device-selection', 'filtered-sum', 'delivery-project'
  ])
  const semantics = order('programming-languages', [
    'evaluation', 'operational/judgments', 'operational/steps', 'operational/outcomes',
    'operational/agreement', 'functions/binding', 'functions/application', 'functions/closures',
    'functions/readback', 'functions/recursion',
    'storage/locations', 'storage/sequence', 'storage/sharing', 'storage/fresh',
    'effects/exceptions', 'effects/frames', 'effects/speculation', 'effects/commute',
    'checking/judgments', 'checking/functions', 'checking/algorithm', 'checking/bidirectional',
    'inference/constraints', 'inference/unification', 'inference/schemes', 'inference/algorithm-w', 'inference/principal', 'inference/value-restriction',
    'safety/progress', 'safety/substitution', 'safety/preservation', 'safety/termination', 'safety/parametricity', 'safety/store-typing', 'safety/state-safety', 'safety/recursion',
    'equivalence/observers', 'equivalence/contexts', 'equivalence/refinement', 'equivalence/outcomes', 'equivalence/motion',
    'simulation/representation', 'simulation/matching', 'simulation/progress', 'simulation/directions',
    'simulation/bisimulation', 'simulation/clients', 'simulation/factories'])
  assert.match(semantics[0].entry.text, /^导读/)
  assert.equal(semantics.at(-1).entry.text.startsWith('第 9 章 · 7'), true)
})

test('the directory and collapsed chapters only contain published articles', () => {
  const { catalog, pages, sidebar } = readBook(docs)
  const dir = 'book/courses/traditional-compiler/'
  const core = catalog.find(c => c.slug === 'traditional-compiler')
  const lm = catalog.find(c => c.slug === 'language-models')
  assert.equal(lm.articles, 125)
  assert.equal(lm.scope, '第 1–45 章')
  assert.equal(lm.chapters, 45)
  assert.equal(core.articles, 79)
  assert.equal(core.chapters, 23)
  assert.equal(core.scope, '第 1–23 章')
  assert.equal(pages.get(dir + 'storage/loads.md').chapter, '数组、地址与可变存储')
  assert.equal(pages.get(dir + 'control-flow/loop-ssa.md').chapter, '沿路径读懂 SSA')
  assert.equal(pages.get(dir + 'project/first-compiler.md').chapter, undefined)
  assert.equal(pages.get(dir + 'project/optimizer.md').chapter, undefined)
  assert.equal(pages.get(dir + 'project/delivery.md').chapter, undefined)
  assert.equal(pages.get(dir + 'backend/diagnose.md').chapter, '从目标文件到宿主调用')
  assert.equal(pages.get(dir + 'optimization/cost.md').chapter, '优化次序与错误定位')
  assert.equal(catalog.find(c => c.slug === 'workloads').scope, '第 4–5 章选讲')
  assert.equal(core.first.link, pages.get(dir + 'index.md').next.link)
  const five = sidebar['/' + dir].flatMap(g => g.items).find(i => i.text.startsWith('第 5 章'))
  assert.equal(five.collapsed, true)
  assert.equal(five.items.length, 6)
  const lesson = pages.get(dir + 'frontend/typing.md')
  assert.equal(lesson.chapter, '名字解析与类型检查')
  assert.equal(lesson.part, '第 5 章 · 3')
  assert.equal(five.items[2].link, lesson.entry.link)
  assert.equal(catalog.find(c => c.slug === 'workloads').selection, true)
  const semantics = catalog.find(c => c.slug === 'programming-languages')
  assert.equal(semantics.chapters, 9)
  assert.equal(semantics.articles, 48)
  assert.equal(semantics.scope, '第 1–9 章')
})

test('two paths use one pair of articles and have distinct return destinations', () => {
  const { pages, paths } = readBook(docs)
  const prefix = 'book/courses/workloads/decoder/'
  const [first, last] = ['forward', 'generation'].map(n => prefix + n + '.md')
  for (const [program, name] of [['compiler', 'shapes'], ['infra', 'requests']]) {
    const route = 'book/' + program + '/paths/' + name
    const key = program + '/' + name
    assert.deepEqual(paths.get(route + '.md').lessons, [first, last])
    const branch = file => pages.get(file).routes.find(r => r.key === key)
    assert.equal(branch(first).next.link, pages.get(last).entry.link + '?via=' + key)
    assert.equal(branch(last).next.link, '/' + route + '.html#continue')
  }
  assert.equal(pages.get(first).next, pages.get(last).entry)
  assert.equal(pages.get(last).next, false)
})

test('reject invalid course and route entries', t => {
  const root = mkdtempSync(join(tmpdir(), 'book-'))
  t.after(() => rmSync(root, { recursive: true }))
  const course = join(root, 'book/courses/x')
  const program = join(root, 'book/demo')
  mkdirSync(course, { recursive: true })
  mkdirSync(join(program, 'paths'), { recursive: true })
  writeFileSync(join(program, 'index.md'), '# Demo')
  writeFileSync(join(program, 'curriculum.md'), '# Overview')
  const index = rows => writeFileSync(join(course, 'index.md'),
    '# X\n<!-- chapters -->\n' + rows + '\n<!-- /chapters -->')
  const row = '- [第 1 章　A](./a.md)'
  index(row)
  writeFileSync(join(course, 'a.md'), '# A')
  const path = join(program, 'paths/a.md')
  writeFileSync(path, '# Read\n1. [B](../../courses/x/b.md)\n## Exit {#continue}')
  assert.throws(() => readBook(root), /选读目标/)
  index(row + '\n' + row)
  assert.throws(() => readBook(root), /重复正文/)
  index(row)
  writeFileSync(join(course, 'b.md'), '# B')
  assert.throws(() => readBook(root), /未登记正文/)
})

test('published aliases cannot overwrite an article or point outside the book', t => {
  const root = mkdtempSync(join(tmpdir(), 'aliases-'))
  t.after(() => rmSync(root, { recursive: true }))
  assert.throws(() => writeAliases(root, { 'notes/a.md': 'book/missing.md' }))
  assert.throws(() => writeAliases(root, { '../a.md': 'book/b.md' }))
  mkdirSync(join(root, 'book'))
  writeFileSync(join(root, 'book/b.html'), 'original')
  const aliases = { 'notes/a.md': 'book/b.md' }
  writeAliases(root, aliases)
  assert.throws(() => writeAliases(root, aliases), /冲突/)
})

test('lab downloads stay separate from the reading order and have one manifest', () => {
  const labs = JSON.parse(readFileSync(join(docs, '../scripts/labs.json'), 'utf8'))
  const { catalog, sidebar, pages } = readBook(docs)
  const sources = labPaths.paths()
  assert.equal(labPages.length, labRoutes.size)
  assert.equal(new Set(labRoutes.values()).size, labPages.length)
  assert.deepEqual(sidebar['/book/labs/'][0].items.map(item => item.link),
    sources.map(({ params }) => '/' + params.lab.replace(/\/index$/, '/') +
      (params.lab.endsWith('/index') ? '' : '.html')))
  for (const { params, content } of sources) {
    assert(!pages.has(params.lab + '.md'))
    assert.match(content, /^# .+/m)
  }
  const names = sources.flatMap(({ content }) => [...content.matchAll(/<LabEntry name="([^"]+)"/g)].map(m => m[1]))
  assert.deepEqual([...new Set(names)].sort(), Object.keys(labs).sort())
  for (const { slug } of catalog) {
    assert(sidebar['/book/courses/' + slug + '/'].some(
      group => group.items.some(link => link.link === '/book/labs/')))
  }
})
