(in-package #:nn)

(defclass sequential (layer)
  ((layers :initform '()
	   :initarg :layers
	   :accessor seq-layers
           :type list)
   (layer-names :initform '()
		:initarg :layer-names
		:accessor seq-layer-names))
  (:documentation "顺序模型。
注意: 本容器假设每个子层满足『单输入单输出、单梯度进单梯度出』的契约。
以下层不满足该契约, 不能直接放入 sequential:
  - rnn-cell : backward 返回多值 (dx, dh-prev); 请用 rnn-sequence 或手动展开
  - multi-head-attention : forward 接受 (q,k,v) 三元组
  - lstm/gru : 返回 (output, h, c) 多值, 且期望 (B,T,D) 输入
如需组合这些层, 请使用对应的包装层 (rnn-sequence 等) 或自定义容器。"))

(defun make-sequential (&key (name "sequential") (trainable t))
  (make-instance 'sequential
		 :name name :trainable trainable))

(defun seq-add! (model layer-or-layers)
  "向 Sequential 模型添加层."
  (let ((layers (if (listp layer-or-layers)
                    layer-or-layers
                    (list layer-or-layers))))
    (setf (seq-layers model)
          (append (seq-layers model) layers))
    (dolist (l layers)
      (setf (seq-layer-names model)
            (append (seq-layer-names model)
                    (list (or (layer-name l) "")))))
    model))

(defun seq-insert! (model index layer)
  "在指定位置插入层，同时同步插入 layer-names。
   使用 append + subseq 构造新列表（而不是 nconc/nreverse），
   避免破坏已有 cons 结构导致的顺序错乱（与 seq-add! 保持一致）。
   防御：若 seq-layer-names 与 seq-layers 长度不一致（历史数据/旧序列化），
   先将 names 补齐到与 layers 等长（缺失位置用空串），再执行插入，
   避免 subseq 越界。"
  (let* ((layers (seq-layers model))
         (names  (seq-layer-names model))
         ;; 1. 对齐 names 到与 layers 等长
         (aligned-names
           (append names
                   (make-list (max 0 (- (length layers) (length names)))
                              :initial-element "")))
         ;; 2. 同步插入 layers 与 names
         (new-layers
           (append (subseq layers 0 index)
                   (list layer)
                   (subseq layers index)))
         (new-names
           (append (subseq aligned-names 0 index)
                   (list (or (layer-name layer) ""))
                   (subseq aligned-names index))))
    (setf (seq-layers model) new-layers)
    (setf (seq-layer-names model) new-names))
  model)

(defmethod forward ((m sequential) input)
  (let ((current input))
    (dolist (layer (seq-layers m))
      (setf current (forward layer current)))
    current))

(defmethod backward ((m sequential) grad-output)
  (let ((current grad-output)
        (reversed (reverse (seq-layers m))))
    (dolist (layer reversed)
      (setf current (backward layer current)))
    current))

(defmethod params ((m sequential))
  (let ((all '()))
    (dolist (layer (seq-layers m))
      (setf all (nconc all (params layer))))
    all))

(defmethod grads ((m sequential))
  (let ((all '()))
    (dolist (layer (seq-layers m))
      (setf all (nconc all (grads layer))))
    all))

(defmethod set-training! ((m sequential) mode)
  (call-next-method)
  (dolist (layer (seq-layers m))
    (set-training! layer mode)))


(defun model-forward (model input)
  "通用前向传播."
  (forward model input))

(defun model-backward (model grad-output)
  "通用反向传播."
  (backward model grad-output))

(defun model-update! (model optimizer)
  "使用优化器更新模型参数。等价于 (update! MODEL OPTIMIZER)。
   保留此名只为兼容旧代码 —— 两条路径现在走同一个方法，步号语义也一致。"
  (update! model optimizer))

(defun collect-all-layers (component)
  "递归收集所有子层."
  (cond
    ((typep component 'sequential)
     (mapcan #'collect-all-layers
             (seq-layers component)))
    ((typep component 'residual)
     (cons component
           (collect-all-layers
            (residual-block component))))
    ((typep component 'transformer-block)
     (cons component
           (mapcan
            #'collect-all-layers
            (list (tb-mha component)
                  (tb-ffn1 component)
                  (tb-ffn2 component)
                  (tb-ln1 component)
                  (tb-ln2 component)
                  (tb-drop1 component)
                  (tb-drop2 component)))))
    ((typep component 'rnn-sequence)
     ;; RNN-SEQUENCE 把参数/梯度委托给内部 CELL；COLLECT-ALL-LAYERS 必须
     ;; 一并返回 CELL，否则「收集到的层」与 PARAMS 的 OWNER 集合不一致
     ;; （例如按层做统计、冻结、检查时会漏掉真正持有参数的层）。
     (cons component
           (when (rnn-seq-cell component)
             (collect-all-layers (rnn-seq-cell component)))))
    (t (list component))))

(defun set-model-training! (model mode)
   "设置整个模型的训练/推理模式（永久生效）。
   该函数会对每一层调用 SET-TRAINING!，使它们不再跟随全局 *TRAINING-MODE*。
   如需临时切换、且之后能被 WITH-TRAINING 覆盖，请改用：
     (with-training nil (forward model x))"
  (set-training! model mode)
  (dolist (layer (collect-all-layers model))
    (set-training! layer mode))
  model)

(defun train! (model)
  "把模型切到训练态（dropout 生效、BN 用 batch 统计量）。返回 MODEL 便于串联。
   加载模型或做推理前忘了切态，是「同一输入两次结果不同」的头号成因。"
  (set-model-training! model t))

(defun eval! (model)
  "把模型切到推理态（dropout 关闭、BN 用 running 统计量）。返回 MODEL。
   LOAD-MODEL 已经默认做了这件事，这里供手工构造模型后显式切换。"
  (set-model-training! model nil))

(defun param-count (model &key trainable-only)
  "统计模型参数量.

   TRAINABLE-ONLY 为真时按每个参数的 OWNER 过滤（与 OPTIMIZER-STEP 的
   跳过规则完全一致），而不是只看外层容器自身的 trainable 标志：
   容器层（sequential/residual/transformer-block/rnn-sequence）的
   PARAMS 会把子层参数摊平并保留各自的 OWNER，冻结子层（如 transformer
   的 ffn1）必须被排除；反之容器本身即使标记 trainable=NIL，优化器仍会
   更新其可训练子层，所以参数统计也应以 OWNER 为准。"
  (let ((total 0))
    (dolist (p (params model))
      ;; 协议约定 PARAMS 的每个元素为 (owner name tensor setter)
      (let* ((owner (first p))
             (tensor (third p))
             (trainable
               (or (not trainable-only)
                   (not (typep owner 'layer))
                   (layer-trainable-p owner))))
        (when (and tensor trainable)
          (incf total (reduce #'* (vt-shape tensor))))))
    total))

(defun compute-grad-norm (model)
  "计算所有梯度的 L2 范数."
  (let ((all-grads (grads model))
        (sq-sum 0.0d0))
    (dolist (g all-grads)
      (let ((tensor (cdr g)))
        (when tensor
          (incf sq-sum
               (vt-item (vt-sum (vt-square tensor)))))))
    (sqrt sq-sum)))


(defun scale-all-grads! (component factor)
  "递归将所有梯度张量乘以 factor（原地修改层内部状态）。
基于 grad-slots 泛型函数定位梯度 slot，避免按名字字符串/白名单的脆弱启发式。"
  (labels ((scale-slots (obj)
             (dolist (slot-name (grad-slots obj))
               (when (and (slot-boundp obj slot-name)
                          (vt-p (slot-value obj slot-name)))
                 (setf (slot-value obj slot-name)
                       (vt-scale (slot-value obj slot-name) factor))))))
    (typecase component
      (sequential (dolist (l (seq-layers component))
                    (scale-all-grads! l factor)))
      (residual (scale-all-grads! (residual-block component) factor))
      (transformer-block
       (dolist (sub (list (tb-mha component)
                          (tb-ffn1 component)
                          (tb-ffn2 component)
                          (tb-ln1 component)
                          (tb-ln2 component)))
         (when sub (scale-all-grads! sub factor))))
      (rnn-sequence
       (when (rnn-seq-cell component)
         (scale-all-grads! (rnn-seq-cell component) factor)))
      (layer (scale-slots component))
      (t nil))))

(defun clipped-gradient-update! (model optimizer max-norm)
  "梯度裁剪后更新参数。
   SCALE-ALL-GRADS! 自身已按容器类型（sequential / residual /
   transformer-block / rnn-sequence）递归到所有子层，因此这里只需
   对 MODEL 调用一次。绝不能再遍历 COLLECT-ALL-LAYERS 后逐个调用，
   否则容器子层会被重复缩放。"
  (let* ((grad-norm (compute-grad-norm model))
         (clip-coeff
           (if (> grad-norm max-norm)
               (/ max-norm grad-norm)
               1.0d0)))
    (unless (= clip-coeff 1.0d0)
      (scale-all-grads! model clip-coeff))
    (model-update! model optimizer)))

(defun tensor-ensure-2d (x)
  "确保张量为 2D: (batch, dim)."
  (if (= (length (vt-shape x)) 1)
      (vt-reshape x
                  (list 1 (first (vt-shape x))))
      x))

(defun tensor-unsqueeze (x &optional (dim 0))
  "在指定维度插入大小为 1 的维度."
  (let ((shape (vt-shape x)))
    (vt-reshape
     x
     (append (subseq shape 0 dim)
             (list 1)
             (subseq shape dim)))))

(defun tensor-one-hot (indices num-classes)
  "将整数索引（任意形状）转换为 (batch, num-classes) 的 one-hot 编码，
   BATCH = 索引元素总数。
   历史实现对 INDICES 直接取 (VT-REF indices i)，在 INDICES 为 2D
   （例如 (batch, seq) 的 token id）时会报「索引数量与维度数不匹配」；
   这里统一先展平。"
  (let* ((flat (assert-index-dtype (vt-flatten indices) "tensor-one-hot: 索引"))
         (batch (reduce #'* (vt-shape flat)))
         (result-data
           (make-array
            (list batch num-classes)
            :element-type 'double-float
            :initial-element 0.0d0)))
    (dotimes (i batch)
      (let ((idx (coerce (vt-ref flat i) 'fixnum)))
        (unless (<= 0 idx (1- num-classes))
          (error "tensor-one-hot: 索引 ~a 超出范围 [0, ~a)"
                 idx (1- num-classes)))
        (setf (aref result-data i idx) 1.0d0)))
    (vt-reshape
     (vt-from-array result-data :fast t)
     (list batch num-classes))))

(defun %mask-true-p (v)
  "掩码元素的真值判定。

   为什么需要它：clvt 引入 :bool 之后（CONVENTIONS §17），一个「掩码」可能是
     · :bool 张量 —— VT-MAP 交给 lambda 的是**裸字节 0/1**；
     · :int8/:int64 张量 —— 旧写法（0/1 整数掩码）仍然合法；
     · 浮点张量 —— 非零即真。
   历史实现写的是 (PLUSP MI)，对裸 0/1 成立、对 T/NIL 直接抛
   「T is not of type NUMBER」；而如果 clvt 日后把逻辑视图（§17.8）透到
   VT-MAP，布尔掩码就会当场炸在这一行。这层判定把两种表示都收下，
   并把「掩码语义 = 非零为真」写成代码而不是口头约定。"
  (if (numberp v) (plusp v) (not (null v))))

(defun tensor-masked-fill (x mask value)
  "将 MASK 为真的位置填充为 VALUE。

   MASK 可以是 :bool（比较/逻辑函数的缺省返回）、整数或浮点张量，
   真值语义统一按「非零为真」。返回值 dtype 跟随 X。
   注意 MASK 只作为**条件**消费：不要拿 :bool 张量去做算术
   （真⊗真 = 真，不是 1），需要乘性掩码请先 (VT-ASTYPE mask :float64)。"
  (vt-map
   (lambda (xi mi)
     (if (%mask-true-p mi) value xi))
   x mask))

(defun tensor-where (condition x y)
  "三元选择（对标 numpy.where(cond, x, y)）。

   CONDITION 同样接受 :bool / 整数 / 浮点，非零为真。
   返回 dtype 为 X 与 Y 的提升结果（BOOLEAN 分支会提升为数值）。"
  (vt-map
   (lambda (c xi yi)
     (if (%mask-true-p c) xi yi))
   condition x y))

;;; ------------------------------------------------------------------
;;; 张量工具族（补齐此前「导出但无定义」的符号）
;;; ------------------------------------------------------------------

(defun tensor-softmax (x &key (axis -1) dtype out)
  "沿 AXIS 做 softmax（封装 vt-softmax）。"
  (vt-softmax x :axis axis :dtype dtype :out out))

(defun tensor-log-softmax (x &key (axis -1) dtype out)
  "沿 AXIS 做 log-softmax（封装 vt-log-softmax）。"
  (vt-log-softmax x :axis axis :dtype dtype :out out))

(defun tensor-gather (x indices &key axis)
  "按索引取值。AXIS 为 NIL 时按展平索引取，否则沿 AXIS gather。
   等价于 torch.gather 的「沿轴取」用法（封装 vt-take）。"
  (assert-index-dtype indices "tensor-gather: 索引")
  (vt-take x indices :axis axis))

(defun tensor-scatter (x indices values &key (mode :raise))
  "按【展平索引】就地写入 VALUES（封装 vt-put，对标 numpy.put）。
   注意：这不是 torch.scatter 的逐维语义，仅支持展平索引写入。"
  (assert-index-dtype indices "tensor-scatter: 索引")
  (vt-put x indices values :mode mode))

(defun tensor-pad (x pad-width &key (mode :constant) (constant-values 0))
  "填充张量。MODE ∈ {:constant :edge :wrap :reflect :symmetric}。"
  (vt-pad x pad-width :mode mode :constant-values constant-values))

(defun tensor-repeat (x repeats &key axis)
  "重复元素（对标 numpy.repeat）。"
  (vt-repeat x repeats :axis axis))

(defun tensor-tile (x reps)
  "平铺构造新数组（对标 numpy.tile）。"
  (vt-tile x reps))

;;; ------------------------------------------------------------------
;;; FLOPs / 参数量估算
;;; ------------------------------------------------------------------

(defun flops-estimate (model &optional input-shape)
  "估算模型单次前向的乘加次数 (MACs) 与参数量，返回 (values MACS PARAMS)。

   INPUT-SHAPE 用于推断卷积层空间尺寸与注意力序列长度；缺失时这些层计 0。
   覆盖 dense / conv2d / embedding / lstm / gru / multi-head-attention /
   transformer-block / batch-norm / layer-norm，其余层计 0。
   这是量级估算，不是逐算子精确计数（例如未计入激活函数与逐元素运算）。"
  (let ((macs 0) (params 0) (hw nil) (seq nil))
    (when input-shape
      (let ((rank (length input-shape)))
        (cond ((= rank 4) (setf hw (list (third input-shape) (fourth input-shape))))
              ((= rank 3) (setf seq (second input-shape))))))
    (labels ((walk (obj)
               (cond
                 ((typep obj 'sequential) (dolist (l (seq-layers obj)) (walk l)))
                 ((typep obj 'residual) (walk (residual-block obj)))
                 ((typep obj 'transformer-block)
                  (walk (tb-mha obj)) (walk (tb-ffn1 obj)) (walk (tb-ffn2 obj))
                  (walk (tb-ln1 obj)) (walk (tb-ln2 obj)))
                 ((typep obj 'dense)
                  (let ((i (dense-in-dim obj))
			(o (dense-out-dim obj)))
                    (when (and i o)
                      (incf macs (* i o))
                      (incf params (+ (* i o)
                                      (if (dense-use-bias-p obj) o 0))))))
                 ((typep obj 'conv2d)
                  (let ((w (conv-weights obj)))
                    (when w
                      (destructuring-bind (oc ic kh kw) (vt-shape w)
                        (incf params (vt-size w))
			(when (conv-use-bias-p obj)
			  (incf params oc))
                        (when hw
                          (let* ((h (first hw)) (wi (second hw))
                                 (ph (first (conv-padding obj)))
                                 (pw (second (conv-padding obj)))
                                 (sh (first (conv-stride obj)))
                                 (sw (second (conv-stride obj)))
                                 (oh (1+ (floor (- (+ h (* 2 ph)) kh) sh)))
                                 (ow (1+ (floor (- (+ wi (* 2 pw)) kw) sw))))
                            (incf macs (* oc ic kh kw oh ow))))))))
                 ((typep obj 'embedding)
                  (incf params (* (emb-num-embeddings obj)
                                  (emb-embedding-dim obj))))
		 ((typep obj 'lstm)
		  (let ((is (lstm-input-size obj))
			(hs (lstm-hidden-size obj)))
		    (when (and is hs)
		      ;; 单步 MACs 乘以序列长度；无 seq 时退化为单步（保守下界）
		      (incf macs (* (or seq 1) 4 hs (+ is hs)))
		      (incf params (* 4 hs (+ is hs 2))))))		 
		 ((typep obj 'gru)
		  (let ((is (gru-input-size obj))
			(hs (gru-hidden-size obj)))
		    (when (and is hs)
		      (incf macs (* (or seq 1) 3 hs (+ is hs)))
		      (incf params (* 3 hs (+ is hs 2))))))
		 ((typep obj 'rnn-sequence)
		  (when (rnn-seq-cell obj) (walk (rnn-seq-cell obj))))
		 ((typep obj 'rnn-cell)
		  (let ((is (rnn-input-size obj))
			(hs (rnn-hidden-size obj)))
		    (when (and is hs)
		      ;; 单步 MACs；作为 RNN-SEQUENCE 子层时 SEQ 由输入形状给出
		      (incf macs (* (or seq 1) hs (+ is hs)))
		      (incf params (* hs (+ is hs 1))))))
		 ((typep obj 'multi-head-attention)
		  (let ((d (mha-embed-dim obj)))
		    (incf params (* 4 d d))
		    (when (mha-use-bias-p obj)
		      (incf params (* 4 d)))
		    (when seq (incf macs (* 4 seq d d)))))
                 ((typep obj 'layer-norm)
                  (when (ln-affine-p obj)
                    (incf params (* 2 (reduce #'* (ln-normalized-shape obj))))))
                 ((typep obj 'batch-norm)
                  (when (bn-affine-p obj)
                    (incf params (* 2 (bn-num-features obj)))))
                 (t nil))))
      (walk model))
    (values macs params)))


;;; ============================================================
;;; 模型序列化：layer <-> plist (基于 CLOS 泛型分发)
;;; ============================================================
;;;
;;; 设计原则：
;;;   - layer->plist  按对象类分派；plist->layer 按 :type 字段分派；
;;;   - 序列化可学习参数 + 运行统计量 (BN running mean/var)；
;;;   - 不序列化梯度 / 前向缓存 / 训练状态 (可重建/重设)；
;;;   - 容器层递归其子层；叶子层各自实现自己的方法；
;;;   - 新增层只需实现 layer->plist 方法 + 在 plist->layer 的 ecase
;;;     里加一个分支，不需要修改其它代码。

(defclass neural-network-compat (sequential)
  ((lr :initarg :lr
       :initform 0.001d0
       :accessor nn-compat-lr)
   (grad-clip :initarg :grad-clip
	      :initform 1.0d0
	      :accessor nn-compat-grad-clip))
  (:documentation "兼容层."))

(defun %serialize-vt (tensor)
  "将张量序列化为 plist (含 shape/dtype/values)；nil 返回 nil。"
  (when tensor
    (list :shape (vt-shape tensor)
          :dtype (vt-dtype tensor)
          :values (vt-to-list tensor))))

(defun %restore-vt (spec)
  "从 %serialize-vt 产生的 plist 还原张量；nil 输入返回 nil。"
  (when spec
    (destructuring-bind (&key shape dtype values) spec
      (vt-reshape (vt-from-sequence values :dtype dtype) shape))))

(defgeneric layer->plist (layer)
  (:documentation "将单个层序列化为 plist。每种层类型实现自己的方法。")
  (:method ((l layer))
    (error "layer->plist: 不支持的层类型 ~a" (class-name (class-of l)))))

;;; ---------- 容器层 ----------

(defmethod layer->plist ((l sequential))
  (list :type 'sequential
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :layers (mapcar #'layer->plist (seq-layers l))))

(defmethod layer->plist ((l residual))
  (list :type 'residual
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :block (layer->plist (residual-block l))))

(defmethod layer->plist ((l transformer-block))
  (list :type 'transformer-block
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :embed-dim (tb-embed-dim l)
        :num-heads (tb-num-heads l)
        :ffn-dim   (tb-ffn-dim l)
        :dropout-rate (tb-dropout-rate l)
        :eps (tb-eps l)
        ;; 子层（含全部参数）
        :mha  (layer->plist (tb-mha  l))
        :ffn1 (layer->plist (tb-ffn1 l))
        :ffn2 (layer->plist (tb-ffn2 l))
        :ln1  (layer->plist (tb-ln1  l))
        :ln2  (layer->plist (tb-ln2  l))))

;;; ---------- Dense / Activation / Flatten ----------

(defmethod layer->plist ((l dense))
  (list :type 'dense
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :in-dim  (dense-in-dim l)
        :out-dim (dense-out-dim l)
        :activation (dense-activation l)
        :use-bias (dense-use-bias-p l)
        :leaky-alpha (dense-leaky-alpha l)
        :weights (%serialize-vt (dense-weights l))
        :bias    (%serialize-vt (dense-bias    l))))

(defmethod layer->plist ((l activation-layer))
  (list :type 'activation-layer
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :kind (activation-kind l)
        :leaky-alpha (act-leaky-alpha l)))

(defmethod layer->plist ((l flatten))
  (list :type 'flatten
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :start-dim (flatten-start-dim l)))

;;; ---------- Conv / Pool ----------

(defmethod layer->plist ((l conv2d))
  (list :type 'conv2d
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :in-channels  (conv-in-channels l)
        :out-channels (conv-out-channels l)
        :kernel-size (conv-kernel-size l)
        :stride (conv-stride l)
        :padding (conv-padding l)
        :use-bias (conv-use-bias-p l)
        :weights (%serialize-vt (conv-weights l))
        :bias    (%serialize-vt (conv-bias    l))))

(defmethod layer->plist ((l max-pool2d))
  (list :type 'max-pool2d
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :kernel-size (pool-kernel-size l)
        :stride (pool-stride l)
        :padding (pool-padding l)))

(defmethod layer->plist ((l avg-pool2d))
  (list :type 'avg-pool2d
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :kernel-size (apool-kernel-size l)
        :stride (apool-stride l)
        :padding (apool-padding l)))

(defmethod layer->plist ((l global-avg-pool2d))
  (list :type 'global-avg-pool2d
        :name (layer-name l)
        :trainable (layer-trainable-p l)))

;;; ---------- Normalization / Dropout ----------

(defmethod layer->plist ((l dropout))
  (list :type 'dropout
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :p (dropout-p l)
        :inverted (dropout-inverted-p l)))

(defmethod layer->plist ((l batch-norm))
  (list :type 'batch-norm
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :num-features (bn-num-features l)
        :eps (bn-eps l)
        :momentum (bn-momentum l)
        :affine (bn-affine-p l)
        :gamma (%serialize-vt (bn-gamma l))
        :beta  (%serialize-vt (bn-beta  l))
        :running-mean (%serialize-vt (bn-running-mean l))
        :running-var  (%serialize-vt (bn-running-var  l))))

(defmethod layer->plist ((l layer-norm))
  (list :type 'layer-norm
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :normalized-shape (ln-normalized-shape l)
        :eps (ln-eps l)
        :affine (ln-affine-p l)
        :gamma (%serialize-vt (ln-gamma l))
        :beta  (%serialize-vt (ln-beta  l))))

;;; ---------- Embedding ----------

(defmethod layer->plist ((l embedding))
  (list :type 'embedding
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :num-embeddings (emb-num-embeddings l)
        :embedding-dim  (emb-embedding-dim l)
        :max-norm (emb-max-norm l)
        :scale-grad-by-freq (emb-scale-grad-by-freq l)
        :weight (%serialize-vt (emb-weight l))))

;;; ---------- RNN / LSTM / GRU ----------

(defmethod layer->plist ((l rnn-cell))
  (list :type 'rnn-cell
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :input-size  (rnn-input-size l)
        :hidden-size (rnn-hidden-size l)
        :activation  (rnn-activation l)
        :wih (%serialize-vt (rnn-wih l))
        :whh (%serialize-vt (rnn-whh l))
        :bih (%serialize-vt (rnn-bih l))))

(defmethod layer->plist ((l lstm))
  (list :type 'lstm
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :input-size  (lstm-input-size l)
        :hidden-size (lstm-hidden-size l)
        :weight-ih (%serialize-vt (lstm-weight-ih l))
        :weight-hh (%serialize-vt (lstm-weight-hh l))
        :bias-ih   (%serialize-vt (lstm-bias-ih   l))
        :bias-hh   (%serialize-vt (lstm-bias-hh   l))
        :h-0 (%serialize-vt (lstm-h-0 l))
        :c-0 (%serialize-vt (lstm-c-0 l))))

(defmethod layer->plist ((l gru))
  (list :type 'gru
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :input-size  (gru-input-size l)
        :hidden-size (gru-hidden-size l)
        :weight-ih (%serialize-vt (gru-weight-ih l))
        :weight-hh (%serialize-vt (gru-weight-hh l))
        :bias-ih   (%serialize-vt (gru-bias-ih   l))
        :bias-hh   (%serialize-vt (gru-bias-hh   l))))

;;; ---------- rnn-sequence ----------

(defmethod layer->plist ((l rnn-sequence))
  (list :type 'rnn-sequence
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        ;; params / grads 都委托给 cell，因此序列化 cell 即可
        :cell (layer->plist (rnn-seq-cell l))))

;;; ---------- Attention ----------

(defmethod layer->plist ((l multi-head-attention))
  (list :type 'multi-head-attention
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :embed-dim (mha-embed-dim l)
        :num-heads (mha-num-heads l)
        :use-bias  (mha-use-bias-p l)
        :dropout-rate (mha-dropout-rate l)
        :w-q (%serialize-vt (mha-wq l))
        :w-k (%serialize-vt (mha-wk l))
        :w-v (%serialize-vt (mha-wv l))
        :w-o (%serialize-vt (mha-wo l))
        :b-q (%serialize-vt (mha-bq l))
        :b-k (%serialize-vt (mha-bk l))
        :b-v (%serialize-vt (mha-bv l))
        :b-o (%serialize-vt (mha-bo l))))

(defmethod layer->plist ((l scaled-dot-product-attention))
  (list :type 'scaled-dot-product-attention
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :dropout-rate (sdpa-dropout-rate l)))

(defmethod layer->plist ((l stop-gradient-node))
  (list :type 'stop-gradient-node
        :name (layer-name l)
        :trainable (layer-trainable-p l)))

;;; ---------- 兼容层 ----------

(defmethod layer->plist ((l neural-network-compat))
  (list :type 'neural-network-compat
        :name (layer-name l)
        :trainable (layer-trainable-p l)
        :lr (nn-compat-lr l)
        :grad-clip (nn-compat-grad-clip l)
        :layers (mapcar #'layer->plist (seq-layers l))))


;;; ============================================================
;;; plist -> layer  (按 :type 字段分派)
;;; ============================================================

(defun plist->layer (p)
  "从 layer->plist 产生的 plist 还原层。"
  (let ((type (getf p :type))
        (name (getf p :name ""))
        (trainable (getf p :trainable t)))
    (ecase type
      ;; ---------- 容器 ----------
      (sequential
       (let ((m (make-sequential :name name)))
         (setf (layer-trainable-p m) trainable)
         (dolist (sub (getf p :layers))
           (seq-add! m (plist->layer sub)))
         m))

      (residual
       (let ((r (make-residual (plist->layer (getf p :block))
                               :name name)))
         (setf (layer-trainable-p r) trainable)
         r))

      (transformer-block
       (let ((tb (make-transformer-block
                  (getf p :embed-dim)
                  (getf p :num-heads)
                  :ffn-dim (getf p :ffn-dim)
                  :dropout-rate (getf p :dropout-rate)
                  :eps (getf p :eps)
                  :name name
                  :trainable trainable)))
         ;; 覆盖构造时创建的默认子层
         (setf (tb-mha  tb) (plist->layer (getf p :mha)))
         (setf (tb-ffn1 tb) (plist->layer (getf p :ffn1)))
         (setf (tb-ffn2 tb) (plist->layer (getf p :ffn2)))
         (setf (tb-ln1  tb) (plist->layer (getf p :ln1)))
         (setf (tb-ln2  tb) (plist->layer (getf p :ln2)))
         tb))

      ;; ---------- Dense / Activation / Flatten ----------
      (dense
       (let ((d (make-dense (getf p :out-dim)
                            :in-dim (getf p :in-dim)
                            :activation (getf p :activation)
                            :use-bias (getf p :use-bias)
                            :leaky-alpha (getf p :leaky-alpha)
                            :name name
                            :trainable trainable)))
         (setf (dense-weights d) (%restore-vt (getf p :weights)))
         (setf (dense-bias    d) (%restore-vt (getf p :bias)))
         d))

      (activation-layer
       (make-activation-layer (getf p :kind)
                              :leaky-alpha (getf p :leaky-alpha)
                              :name name
                              :trainable trainable))

      (flatten
       (let ((f (make-flatten :start-dim (getf p :start-dim)
                              :name name)))
         (setf (layer-trainable-p f) trainable)
         f))

      ;; ---------- Conv / Pool ----------
      (conv2d
       (let ((c (make-conv2d (getf p :out-channels)
                             (getf p :kernel-size)
                             :in-channels (getf p :in-channels)
                             :stride (getf p :stride)
                             :padding (getf p :padding)
                             :use-bias (getf p :use-bias)
                             :name name
                             :trainable trainable)))
         (setf (conv-weights c) (%restore-vt (getf p :weights)))
         (setf (conv-bias    c) (%restore-vt (getf p :bias)))
         c))

      (max-pool2d
       (make-max-pool2d (getf p :kernel-size)
                        :stride (getf p :stride)
                        :padding (getf p :padding)
                        :name name
                        :trainable trainable))

      (avg-pool2d
       (make-avg-pool2d (getf p :kernel-size)
                        :stride (getf p :stride)
                        :padding (getf p :padding)
                        :name name
                        :trainable trainable))

      (global-avg-pool2d
       (make-global-avg-pool2d :name name
                               :trainable trainable))

      ;; ---------- Normalization / Dropout ----------
      (dropout
       (let ((d (make-dropout (getf p :p)
                              :name name
                              :inverted (getf p :inverted))))
         (setf (layer-trainable-p d) trainable)
         d))

      (batch-norm
       (let ((bn (make-batch-norm (getf p :num-features)
                                  :eps (getf p :eps)
                                  :momentum (getf p :momentum)
                                  :affine (getf p :affine)
                                  :name name
                                  :trainable trainable)))
         (setf (bn-gamma        bn) (%restore-vt (getf p :gamma)))
         (setf (bn-beta         bn) (%restore-vt (getf p :beta)))
         (setf (bn-running-mean bn) (%restore-vt (getf p :running-mean)))
         (setf (bn-running-var  bn) (%restore-vt (getf p :running-var)))
         bn))

      (layer-norm
       (let ((ln (make-layer-norm (getf p :normalized-shape)
                                  :eps (getf p :eps)
                                  :affine (getf p :affine)
                                  :name name
                                  :trainable trainable)))
         (setf (ln-gamma ln) (%restore-vt (getf p :gamma)))
         (setf (ln-beta  ln) (%restore-vt (getf p :beta)))
         ln))

      ;; ---------- Embedding ----------
      (embedding
       (let ((e (make-embedding (getf p :num-embeddings)
                                (getf p :embedding-dim)
                                :max-norm (getf p :max-norm)
                                :scale-grad-by-freq (getf p :scale-grad-by-freq)
                                :name name
                                :trainable trainable)))
         (setf (emb-weight e) (%restore-vt (getf p :weight)))
         e))

      ;; ---------- RNN / LSTM / GRU ----------
      (rnn-cell
       (let ((r (make-rnn-cell (getf p :input-size)
                               (getf p :hidden-size)
                               :activation (getf p :activation)
                               :name name
                               :trainable trainable)))
         (setf (rnn-wih r) (%restore-vt (getf p :wih)))
         (setf (rnn-whh r) (%restore-vt (getf p :whh)))
         (setf (rnn-bih r) (%restore-vt (getf p :bih)))
         r))

      (lstm
       (let ((l (make-lstm (getf p :input-size)
                           (getf p :hidden-size)
                           :name name
                           :trainable trainable
                           :h-0 (%restore-vt (getf p :h-0))
                           :c-0 (%restore-vt (getf p :c-0)))))
         (setf (lstm-weight-ih l) (%restore-vt (getf p :weight-ih)))
         (setf (lstm-weight-hh l) (%restore-vt (getf p :weight-hh)))
         (setf (lstm-bias-ih   l) (%restore-vt (getf p :bias-ih)))
         (setf (lstm-bias-hh   l) (%restore-vt (getf p :bias-hh)))
         l))

      (gru
       (let ((g (make-gru (getf p :input-size)
                          (getf p :hidden-size)
                          :name name
                          :trainable trainable)))
         (setf (gru-weight-ih g) (%restore-vt (getf p :weight-ih)))
         (setf (gru-weight-hh g) (%restore-vt (getf p :weight-hh)))
         (setf (gru-bias-ih   g) (%restore-vt (getf p :bias-ih)))
         (setf (gru-bias-hh   g) (%restore-vt (getf p :bias-hh)))
         g))

      (rnn-sequence
       (make-instance 'rnn-sequence
                      :cell (plist->layer (getf p :cell))
                      :name name
                      :trainable trainable))

      ;; ---------- Attention ----------
      (multi-head-attention
       (let ((m (make-multi-head-attention
                 (getf p :embed-dim)
                 (getf p :num-heads)
                 :use-bias (getf p :use-bias)
                 :dropout-rate (getf p :dropout-rate)
                 :name name
                 :trainable trainable)))
         (setf (mha-wq m) (%restore-vt (getf p :w-q)))
         (setf (mha-wk m) (%restore-vt (getf p :w-k)))
         (setf (mha-wv m) (%restore-vt (getf p :w-v)))
         (setf (mha-wo m) (%restore-vt (getf p :w-o)))
         (setf (mha-bq m) (%restore-vt (getf p :b-q)))
         (setf (mha-bk m) (%restore-vt (getf p :b-k)))
         (setf (mha-bv m) (%restore-vt (getf p :b-v)))
         (setf (mha-bo m) (%restore-vt (getf p :b-o)))
         m))

      (scaled-dot-product-attention
       (make-scaled-dot-product-attention
        :dropout-rate (getf p :dropout-rate)
        :name name :trainable trainable))
      
      (stop-gradient-node
       (make-stop-gradient :name name
                           :trainable trainable))
      ;; ---------- 兼容层 ----------
      (neural-network-compat
       (let ((m (make-instance 'neural-network-compat
                               :name name
                               :trainable trainable
                               :lr (getf p :lr)
                               :grad-clip (getf p :grad-clip))))
         (dolist (sub (getf p :layers))
           (seq-add! m (plist->layer sub)))
         m)))))

;;; ---------- 顶层 API ----------

(defun model->plist (model)
  "将模型序列化为 plist。"
  (layer->plist model))

(defun plist->model (plist)
  "从 plist 反序列化模型。"
  (plist->layer plist))

(defun save-model (model filepath)
  "保存模型到文件。*print-readably* 保证结构可无损读回。"
  (with-open-file (out filepath :direction :output
                                :if-exists :supersede)
    (let ((*print-readably* t)
          (*print-pretty* nil)
          (*package* (find-package :nn)))
      (write (model->plist model) :stream out))))

(defun load-model (filepath)
  "从文件加载模型，**并切到推理态**。

   安全说明：模型文件只是纯数据的 plist，不需要任何读宏求值。
   这里显式把 *READ-EVAL* 绑定为 NIL —— 否则恶意模型文件中的
   #.(...) 会在 READ 阶段就被求值，等价于任意代码执行
   （例如 #.(删除整个目录) 这种形式）。

   为什么加载后直接切推理态：LOAD → 预测 是最常见的用法，而 *TRAINING-MODE*
   默认是 T，于是 dropout 仍然生效、BN 用 batch 统计量 —— 同一输入两次结果
   不同，且没有任何报错。要继续训练，显式调 (TRAIN! MODEL)。"
  (with-open-file (in filepath :direction :input)
    (let ((*package* (find-package :nn))
          (*read-eval* nil))
      (let ((model (plist->model (read in))))
        ;; 存档可能是 f32 时代的产物（或从别处转来的权重）。这里归一到
        ;; 单一计算域，而不是留给每一层的闸门逐个折 —— 那样第一次 forward
        ;; 会把每个参数都 astype 一遍，纯浪费。
        (normalize-params! model)
        (set-model-training! model nil)
        model))))



(defun find-slot-value (obj name)
  "在对象中查找名为 NAME 的权重 slot."
  (let ((class (class-of obj)))
    (dolist (slot (c2mop:class-slots class))
      (when (string-equal
             (symbol-name
              (c2mop:slot-definition-name slot))
             name)
        (return-from find-slot-value
          (if (slot-boundp
               obj
               (c2mop:slot-definition-name slot))
              (slot-value
               obj
               (c2mop:slot-definition-name slot))
              nil))))
    nil))

(defun slot-exists-p-by-name (obj name)
  "检查对象是否存在指定名称的 slot."
  (let ((class (class-of obj)))
    (dolist (slot (c2mop:class-slots class))
      (when (string-equal
             (symbol-name
              (c2mop:slot-definition-name slot))
             name)
        (return-from slot-exists-p-by-name t)))
    nil))

(defun set-slot-value-by-name (obj name value)
  "按名字设置 slot 值."
  (let ((class (class-of obj)))
    (dolist (slot (c2mop:class-slots class))
      (when (string-equal
             (symbol-name
              (c2mop:slot-definition-name slot))
             name)
        (setf (slot-value
               obj
               (c2mop:slot-definition-name slot))
              value)
        (return-from set-slot-value-by-name)))))

;;; ------------------------------------------------------------------
;;; copy-network：基于 CLOS 泛型分发的深拷贝
;;; ------------------------------------------------------------------
;;; 每种层通过自己的 copy-network 方法决定复制哪些字段；
;;; 容器层递归子层；未识别的层落到 layer 兜底分支。
;;;
;;; 使用 CLOS 分发（不是 typecase），新增层只需加一个方法，
;;; 不需要修改 copy-network 本身。

(defun copy-layer-name (source)
  "给源层生成副本名（原名 + \"-copy\"）。"
  (concatenate 'string (layer-name source) "-copy"))

(defgeneric copy-network (source)
  (:documentation "深拷贝网络/层。

  返回一个与 SOURCE 结构、配置、可学习参数、运行统计量一致，
  但底层张量完全独立的新对象。

  每种层通过自己的 copy-network 方法决定复制哪些字段；
  用户自定义层若不实现自己的方法，将落到 layer 兜底分支
  （只保留 name/trainable，不复制任何张量）。

  容器层（sequential / residual / transformer-block）递归子层。")
  ;; ---- 兜底：未知层只复制 name/trainable ----
  (:method ((source layer))
    (make-instance (class-of source)
                   :name (copy-layer-name source)
                   :trainable (layer-trainable-p source)))
  ;; ---- 非层对象：直接返回自身 ----
  (:method ((source t)) source))

(defmethod copy-network :around ((source layer))
  "深拷贝同时保留 LAYER 的局部 TRAINING 覆盖状态（若源层从未设置过，
   则保持新对象该槽 unbound，继续跟随全局 *TRAINING-MODE*）。"
  (let ((copy (call-next-method)))
    (when (and (typep copy 'layer)
               (slot-boundp source 'training))
      (setf (slot-value copy 'training) (slot-value source 'training)))
    copy))

;;; ---------- 容器层 ----------

(defmethod copy-network ((source sequential))
  (let ((copy (make-sequential :name (copy-layer-name source)
                               :trainable (layer-trainable-p source))))
    (dolist (layer (seq-layers source))
      (seq-add! copy (copy-network layer)))
    ;; 保留自定义的层名列表（SEQ-INSERT!/手工改名后可能与 LAYER-NAME 不同步）
    (when (seq-layer-names source)
      (setf (seq-layer-names copy) (copy-list (seq-layer-names source))))
    copy))

(defmethod copy-network ((source residual))
  (make-residual (copy-network (residual-block source))
                 :name (copy-layer-name source)
                 :trainable (layer-trainable-p source)))

(defmethod copy-network ((source transformer-block))
  (let ((copy (make-transformer-block
               (tb-embed-dim source)
               (tb-num-heads source)
               :ffn-dim (tb-ffn-dim source)
               :dropout-rate (tb-dropout-rate source)
               :eps (tb-eps source)
               :name (copy-layer-name source)
               :trainable (layer-trainable-p source))))
    ;; 用深拷贝覆盖构造时自动创建的子层
    (setf (tb-mha  copy) (copy-network (tb-mha  source))
          (tb-ffn1 copy) (copy-network (tb-ffn1 source))
          (tb-ffn2 copy) (copy-network (tb-ffn2 source))
          (tb-ln1  copy) (copy-network (tb-ln1  source))
          (tb-ln2  copy) (copy-network (tb-ln2  source))
          ;; drop1/drop2 虽然无参数，但 p / inverted / training 都是可改配置，
          ;; 不能假设仍等于构造时的 DROPOUT-RATE。
          (tb-drop1 copy) (and (tb-drop1 source)
                               (copy-network (tb-drop1 source)))
          (tb-drop2 copy) (and (tb-drop2 source)
                               (copy-network (tb-drop2 source))))
    copy))

;;; ---------- 全连接 / 卷积 / 池化 ----------

(defmethod copy-network ((source dense))
  (let ((copy (make-dense (dense-out-dim source)
                          :in-dim (dense-in-dim source)
                          :activation (dense-activation source)
                          :use-bias (dense-use-bias-p source)
                          :leaky-alpha (dense-leaky-alpha source)
                          :weight-init (dense-weight-init source)
                          :bias-init (dense-bias-init source)
                          :name (copy-layer-name source)
                          :trainable (layer-trainable-p source))))
    (when (dense-weights source)
      (setf (dense-weights copy) (vt-copy (dense-weights source))))
    (when (dense-bias source)
      (setf (dense-bias copy) (vt-copy (dense-bias source))))
    copy))

(defmethod copy-network ((source conv2d))
  (let ((copy (make-conv2d (conv-out-channels source)
                           (conv-kernel-size source)
                           :in-channels (conv-in-channels source)
                           :stride (conv-stride source)
                           :padding (conv-padding source)
                           :use-bias (conv-use-bias-p source)
                           :weight-init (conv-weight-init source)
                           :name (copy-layer-name source)
                           :trainable (layer-trainable-p source))))
    (when (conv-weights source)
      (setf (conv-weights copy) (vt-copy (conv-weights source))))
    (when (conv-bias source)
      (setf (conv-bias copy) (vt-copy (conv-bias source))))
    copy))

(defmethod copy-network ((source max-pool2d))
  (make-max-pool2d (pool-kernel-size source)
                   :stride (pool-stride source)
                   :padding (pool-padding source)
                   :name (copy-layer-name source)
                   :trainable (layer-trainable-p source)))

(defmethod copy-network ((source avg-pool2d))
  (make-avg-pool2d (apool-kernel-size source)
                   :stride (apool-stride source)
                   :padding (apool-padding source)
                   :name (copy-layer-name source)
                   :trainable (layer-trainable-p source)))

(defmethod copy-network ((source global-avg-pool2d))
  (make-global-avg-pool2d :name (copy-layer-name source)
                          :trainable (layer-trainable-p source)))

;;; ---------- 归一化 / Dropout ----------

(defmethod copy-network ((source batch-norm))
  (let ((copy (make-batch-norm (bn-num-features source)
                               :eps (bn-eps source)
                               :momentum (bn-momentum source)
                               :affine (bn-affine-p source)
                               :name (copy-layer-name source)
                               :trainable (layer-trainable-p source))))
    ;; 可学习参数
    (when (bn-gamma source)
      (setf (bn-gamma copy) (vt-copy (bn-gamma source))))
    (when (bn-beta source)
      (setf (bn-beta copy) (vt-copy (bn-beta source))))
    ;; 运行时统计量
    (when (bn-running-mean source)
      (setf (bn-running-mean copy) (vt-copy (bn-running-mean source))))
    (when (bn-running-var source)
      (setf (bn-running-var copy) (vt-copy (bn-running-var source))))
    copy))

(defmethod copy-network ((source layer-norm))
  (let ((copy (make-layer-norm (ln-normalized-shape source)
                               :eps (ln-eps source)
                               :affine (ln-affine-p source)
                               :name (copy-layer-name source)
                               :trainable (layer-trainable-p source))))
    (when (ln-gamma source)
      (setf (ln-gamma copy) (vt-copy (ln-gamma source))))
    (when (ln-beta source)
      (setf (ln-beta copy) (vt-copy (ln-beta source))))
    copy))

(defmethod copy-network ((source dropout))
  (make-dropout (dropout-p source)
                :name (copy-layer-name source)
                :inverted (dropout-inverted-p source)
                :trainable (layer-trainable-p source)))

;;; ---------- 激活 / Flatten ----------

(defmethod copy-network ((source activation-layer))
  (make-activation-layer (activation-kind source)
                         :leaky-alpha (act-leaky-alpha source)
                         :name (copy-layer-name source)
                         :trainable (layer-trainable-p source)))

(defmethod copy-network ((source flatten))
  (make-flatten :start-dim (flatten-start-dim source)
                :name (copy-layer-name source)
                :trainable (layer-trainable-p source)))

;;; ---------- Embedding ----------

(defmethod copy-network ((source embedding))
  (let ((copy (make-embedding (emb-num-embeddings source)
                              (emb-embedding-dim source)
                              :max-norm (emb-max-norm source)
                              :scale-grad-by-freq
                              (emb-scale-grad-by-freq source)
                              :name (copy-layer-name source)
                              :trainable (layer-trainable-p source))))
    (when (emb-weight source)
      (setf (emb-weight copy) (vt-copy (emb-weight source))))
    copy))

;;; ---------- 循环层 ----------

(defmethod copy-network ((source rnn-cell))
  (let ((copy (make-rnn-cell (rnn-input-size source)
                             (rnn-hidden-size source)
                             :activation (rnn-activation source)
                             :name (copy-layer-name source)
                             :trainable (layer-trainable-p source))))
    (when (rnn-wih source) (setf (rnn-wih copy) (vt-copy (rnn-wih source))))
    (when (rnn-whh source) (setf (rnn-whh copy) (vt-copy (rnn-whh source))))
    (when (rnn-bih source) (setf (rnn-bih copy) (vt-copy (rnn-bih source))))
    ;; 链式调用状态（forward 会更新 rnn-state，并影响下一次 forward 的 h_prev）
    ;; 属于可观察行为的一部分：深拷贝必须复制它，否则拷贝与源的下一次前向
    ;; 会从不同隐状态出发（与 LSTM/GRU 复制 h-0/c-0 同理）。
    (when (rnn-state source)
      (setf (rnn-state copy) (vt-copy (rnn-state source))))
    copy))

(defmethod copy-network ((source lstm))
  (let ((copy (make-lstm (lstm-input-size source)
                         (lstm-hidden-size source)
                         :name (copy-layer-name source)
                         :trainable (layer-trainable-p source)
                         :h-0 (and (lstm-h-0 source)
                                   (vt-copy (lstm-h-0 source)))
                         :c-0 (and (lstm-c-0 source)
                                   (vt-copy (lstm-c-0 source))))))
    (when (lstm-weight-ih source)
      (setf (lstm-weight-ih copy) (vt-copy (lstm-weight-ih source))))
    (when (lstm-weight-hh source)
      (setf (lstm-weight-hh copy) (vt-copy (lstm-weight-hh source))))
    (when (lstm-bias-ih source)
      (setf (lstm-bias-ih copy) (vt-copy (lstm-bias-ih source))))
    (when (lstm-bias-hh source)
      (setf (lstm-bias-hh copy) (vt-copy (lstm-bias-hh source))))
    copy))

(defmethod copy-network ((source gru))
  (let ((copy (make-gru (gru-input-size source)
                        (gru-hidden-size source)
                        :name (copy-layer-name source)
                        :trainable (layer-trainable-p source))))
    (when (gru-weight-ih source)
      (setf (gru-weight-ih copy) (vt-copy (gru-weight-ih source))))
    (when (gru-weight-hh source)
      (setf (gru-weight-hh copy) (vt-copy (gru-weight-hh source))))
    (when (gru-bias-ih source)
      (setf (gru-bias-ih copy) (vt-copy (gru-bias-ih source))))
    (when (gru-bias-hh source)
      (setf (gru-bias-hh copy) (vt-copy (gru-bias-hh source))))
    copy))

;;; ---------- 注意力 ----------

(defmethod copy-network ((source multi-head-attention))
  (let ((copy (make-multi-head-attention
               (mha-embed-dim source)
               (mha-num-heads source)
               :use-bias (mha-use-bias-p source)
               :dropout-rate (mha-dropout-rate source)
               :name (copy-layer-name source)
               :trainable (layer-trainable-p source))))
    (when (mha-wq source) (setf (mha-wq copy) (vt-copy (mha-wq source))))
    (when (mha-wk source) (setf (mha-wk copy) (vt-copy (mha-wk source))))
    (when (mha-wv source) (setf (mha-wv copy) (vt-copy (mha-wv source))))
    (when (mha-wo source) (setf (mha-wo copy) (vt-copy (mha-wo source))))
    (when (mha-bq source) (setf (mha-bq copy) (vt-copy (mha-bq source))))
    (when (mha-bk source) (setf (mha-bk copy) (vt-copy (mha-bk source))))
    (when (mha-bv source) (setf (mha-bv copy) (vt-copy (mha-bv source))))
    (when (mha-bo source) (setf (mha-bo copy) (vt-copy (mha-bo source))))
    copy))

(defmethod copy-network ((source scaled-dot-product-attention))
  (make-scaled-dot-product-attention
   :dropout-rate (sdpa-dropout-rate source)
   :name (copy-layer-name source)
   :trainable (layer-trainable-p source)))

;;; ---------- 兼容层 ----------

(defmethod copy-network ((source neural-network-compat))
  (let ((copy (make-instance 'neural-network-compat
                             :name (copy-layer-name source)
                             :trainable (layer-trainable-p source)
                             :lr (nn-compat-lr source)
                             :grad-clip (nn-compat-grad-clip source))))
    (dolist (layer (seq-layers source))
      (seq-add! copy (copy-network layer)))
    copy))

(defun tensor-top-k (x k &key (axis -1))
  "沿 AXIS 取 top-k（默认最后一维），返回 (values 值张量 索引张量)。
   索引张量为 :int64，与 torch.topk 对齐。

   语义：对除 AXIS 之外的每个位置（切片 × 尾部），独立地在该轴方向上排序取前 K。
   实现要点：把张量视作 [切片][AXIS][尾部] 三段，
   元素 (s, i, t) 的扁平下标 = s*AXIS*尾部 + i*尾部 + t；
   对每个 (s, t) 做一次部分选择排序，避免整体排序。"
  (let* ((shape (vt-shape x))
         (rank (length shape))
         (actual-axis (if (< axis 0) (+ rank axis) axis))
         (axis-size (nth actual-axis shape))
         (effective-k (min k axis-size))
         (out-shape (let ((s (copy-list shape)))
                      (setf (nth actual-axis s) effective-k)
                      s))
         (tail-size (if (= actual-axis (1- rank))
                        1
                        (reduce #'* (subseq shape (1+ actual-axis)))))
         (num-slices (if (= actual-axis 0)
                         1
                         (reduce #'* (subseq shape 0 actual-axis))))
         (slice-size (* axis-size tail-size))
         (out-slice-size (* effective-k tail-size))
         (flat (vt-flatten x))            ; vt-flatten 返回逻辑顺序的副本
         (data (vt-data flat))
         (off (vt-offset flat))
         (total-out (reduce #'* out-shape))
         (result-vals (make-array total-out :element-type 'double-float))
         (result-idxs (make-array total-out :element-type 'fixnum))
         (cand (make-array axis-size :element-type 'double-float))
         (cand-idx (make-array axis-size :element-type 'fixnum)))
    (dotimes (s num-slices)
      (let ((slice-start (* s slice-size))
            (dst-start (* s out-slice-size)))
        (dotimes (ti tail-size)
          ;; 收集该 (切片, 尾部位置) 上沿 AXIS 的全部候选
          (dotimes (i axis-size)
            (setf (aref cand i)
                  (coerce (aref data (+ off slice-start (* i tail-size) ti))
                          'double-float)
                  (aref cand-idx i) i))
          ;; 部分选择排序：依次把第 kk 大换到位置 kk
          (dotimes (kk effective-k)
            (let ((best kk))
              (loop for i from (1+ kk) below axis-size
                    when (> (aref cand i) (aref cand best))
                      do (setf best i))
              (unless (= best kk)
                (rotatef (aref cand kk) (aref cand best))
                (rotatef (aref cand-idx kk) (aref cand-idx best)))
              (setf (aref result-vals (+ dst-start (* kk tail-size) ti))
                    (aref cand kk)
                    (aref result-idxs (+ dst-start (* kk tail-size) ti))
                    (aref cand-idx kk)))))))
    (values
     (vt-reshape (vt-from-array result-vals :fast t) out-shape)
     (vt-reshape (vt-from-array result-idxs :fast t :dtype :int64)
                 out-shape))))


;; ---- zero-grad! 重写：基于 grad-slots 泛型函数 + zero-grad-children 递归，
;; ---- 不再依赖 slot 名字白名单启发式，多层同类网络（如多个 dense/conv/lstm）
;; ---- 每层都被自己的 grad-slots 方法正确清零，不会遗漏也不会误清。

(defmethod zero-grad-children ((c t)) '())

(defmethod zero-grad-children ((m sequential))
  (coerce (seq-layers m) 'list))

(defmethod zero-grad-children ((l residual))
  (list (residual-block l)))

;; ffn1/ffn2 本身就是 dense，不需要再往下递归
(defmethod zero-grad-children ((l transformer-block))
  (list (tb-mha l) (tb-ffn1 l) (tb-ffn2 l)
        (tb-ln1 l) (tb-ln2 l) (tb-drop1 l) (tb-drop2 l)))

(defmethod zero-grad-children ((l neural-network-compat))
  (coerce (seq-layers l) 'list))

(defmethod zero-grad! ((component null)) nil)

(defmethod zero-grad! ((component t))
  ;; 梯度清零与「是否参与更新」解耦。冻结层同样要清零，
  ;; 否则上一次的陈旧梯度会在 update 时被重新施加。
  (when (typep component 'layer)
    (dolist (slot-name (grad-slots component))
      (when (and (slot-boundp component slot-name)
                 (vt-p (slot-value component slot-name)))
        (setf (slot-value component slot-name) nil))))
  (dolist (child (zero-grad-children component))
    (when child (zero-grad! child))))



(defun clear-all-gradients! (model)
  "zero-grad! 的别名."
  (zero-grad! model))

(defmethod transient-cache-slots ((c t)) '())

(defmethod clear-forward-cache! ((component null)) nil)

(defmethod clear-forward-cache! ((component t)) nil)

(defmethod clear-forward-cache! ((component layer))
  (dolist (slot-name (transient-cache-slots component))
    (when (slot-boundp component slot-name)
      (setf (slot-value component slot-name) nil))))

(defmethod clear-forward-cache! ((component sequential))
  (dolist (layer (seq-layers component))
    (clear-forward-cache! layer)))

(defmethod clear-forward-cache! ((component residual))
  (when (residual-block component)
    (clear-forward-cache! (residual-block component))))

(defmethod clear-forward-cache! ((component transformer-block))
  (dolist (sub (list (tb-mha component)
                     (tb-ffn1 component)
                     (tb-ffn2 component)
                     (tb-ln1 component)
                     (tb-ln2 component)
                     (tb-drop1 component)
                     (tb-drop2 component)))
    (when sub (clear-forward-cache! sub))))

(defmethod clear-step-caches! ((component null)) nil)

(defmethod clear-step-caches! ((component t)) nil)

(defmethod clear-step-caches! ((component layer))
  (dolist (slot-name (cache-slots component))
    (when (slot-boundp component slot-name)
      (setf (slot-value component slot-name) nil))))

(defmethod clear-step-caches! ((component sequential))
  (dolist (layer (seq-layers component))
    (clear-step-caches! layer)))

(defmethod clear-step-caches! ((component residual))
  (when (residual-block component)
    (clear-step-caches! (residual-block component))))

(defmethod clear-step-caches! ((component transformer-block))
  (dolist (sub (list (tb-mha component)
                     (tb-ffn1 component)
                     (tb-ffn2 component)
                     (tb-ln1 component)
                     (tb-ln2 component)
                     (tb-drop1 component)
                     (tb-drop2 component)))
    (when sub (clear-step-caches! sub))))

(defun build-model (model &optional dummy-input)
  "强制初始化模型中所有延迟参数.

   对于 LSTM/GRU/MHA 等构造时已知维度的层, 直接初始化.
   对于 Dense/Conv 等依赖输入维度的层, 必须提供 DUMMY-INPUT
   执行一次虚拟前向传播来推断维度.

   执行完毕后会自动清理产生的中间缓存, 模型处于干净可用状态.

   示例:
     (build-model my-lstm) ; 纯 RNN 不需要 dummy-input
     (build-model my-cnn (vt-zeros (list 1 3 28 28))) ; CNN 需要"
  ;; 1. 显式触发那些不需要输入就能构建的层
  (dolist (l (collect-all-layers model))
    (typecase l
      (lstm (ensure-lstm-params l))
      (gru (ensure-gru-params l))
      (rnn-cell (ensure-rnn-cell-params l))
      (multi-head-attention (ensure-mha-params l))
      ;; rnn-sequence 的参数全部委托给内部 cell：
      ;; 不显式初始化的话 PARAM-COUNT 会返回 0，训练前也无法检查参数量。
      (rnn-sequence
       (when (rnn-seq-cell l) (ensure-rnn-cell-params (rnn-seq-cell l))))
      ;; 归一化层的参数不依赖输入维度（num-features / normalized-shape
      ;; 构造时已知），同样可以立即初始化；否则 build-model 之后
      ;; PARAM-COUNT 仍为 0，直到第一次 forward 才"凭空"长出参数。
      (batch-norm
       (unless (bn-gamma l)
         (let ((nf (bn-num-features l)))
           (setf (bn-gamma l) (vt-ones (list nf))
                 (bn-beta l) (vt-zeros (list nf))
                 (bn-running-mean l) (vt-zeros (list nf))
                 (bn-running-var l) (vt-ones (list nf))))))
      (layer-norm
       (unless (ln-gamma l)
         (let ((shape (ln-normalized-shape l)))
           (setf (ln-gamma l) (vt-ones shape)
                 (ln-beta l) (vt-zeros shape)))))
      ;; Embedding 只需知道词表大小即可初始化
      (embedding
       (unless (emb-weight l)
         ;; 传入一个假的索引 0 触发初始化
	 (forward l (vt-from-sequence '(0) :dtype :int64))))
      (t nil)))

  ;; 2. 如果提供了 dummy-input，跑一次前向传播打通剩余层。
  ;;    这是「形状推断」的干跑，不是一次真实训练步：必须避免副作用
  ;;    （后果见 build-model 文档"模型处于干净可用状态"）：
  ;;     · 默认切到推理模式，避免 dropout 掷随机数污染随机流；
  ;;     · 快照/还原 BN 运行统计量，即使某层被显式 set-training! 成训练态，
  ;;       也不会被 dummy 输入（例如全零）污染 running-mean/var。
  (when dummy-input
    (let ((bn-stats
            (loop for l in (collect-all-layers model)
                  when (typep l 'batch-norm)
                    collect (list l (bn-running-mean l) (bn-running-var l)))))
      (let ((*training-mode* nil))
        (forward model dummy-input))
      (dolist (entry bn-stats)
        (destructuring-bind (l rm rv) entry
          (setf (bn-running-mean l) rm
                (bn-running-var l) rv)))))

  ;; 3. 核心步骤：清理 dry-run 留下的所有垃圾缓存。
  ;;    dry-run 之后不接 backward，所以用「清全部」的 CLEAR-STEP-CACHES!，
  ;;    而不是只清可丢弃缓存的 CLEAR-FORWARD-CACHE!。
  (clear-step-caches! model)

  model)

;;; ---- rnn-sequence 的容器式方法 (追加到 nn-model.lisp 末尾) ----

(defmethod zero-grad-children ((l rnn-sequence))
  (list (rnn-seq-cell l)))

(defmethod clear-forward-cache! ((l rnn-sequence))
  ;; 先清自身缓存, 再递归清 cell 的缓存
  (call-next-method)
  (when (rnn-seq-cell l)
    (clear-forward-cache! (rnn-seq-cell l))))

(defmethod clear-step-caches! ((l rnn-sequence))
  (call-next-method)
  (when (rnn-seq-cell l)
    (clear-step-caches! (rnn-seq-cell l))))

(defmethod copy-network ((source rnn-sequence))
  (let ((copy (make-rnn-sequence
               (rnn-input-size  (rnn-seq-cell source))
               (rnn-hidden-size (rnn-seq-cell source))
               :activation (rnn-activation (rnn-seq-cell source))
               :name (copy-layer-name source)
               :trainable (layer-trainable-p source))))
    ;; 用深拷贝覆盖默认创建的 cell
    (setf (slot-value copy 'cell)
          (copy-network (rnn-seq-cell source)))
    copy))
