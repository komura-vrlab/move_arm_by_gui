/**
 * CCD IK Algorithm Implementation for Avatar Arm Control
 * Cyclic Coordinate Descent Inverse Kinematics
 * 
 * 7DOF 4-Link Arm Chain: Shoulder -> UpperArm -> ForeArm -> Hand
 */

class CCDSolver {
    constructor() {
        this.tolerance = 0.01; // 収束判定の許容誤差
        this.maxIterations = 20; // 最大反復回数
        this.jointConstraints = {}; // 関節制約
        this.debugMode = true;
        this.orientationWeight = 0.3; // 姿勢制御の重み
    }

    /**
     * CCDアルゴリズムでIK解を計算
     * @param {Array} joints - ジョイント配列 [{position: Vector3, bone: Bone}]
     * @param {BABYLON.Vector3} targetPosition - 目標位置
     * @param {BABYLON.Vector3} targetRotation - 目標姿勢
     * @returns {Object} - {solved: boolean, iterations: number, error: number}
     */
    solve(joints, targetPosition, targetRotation) {
        if (joints.length < 2) {
            return {solved: false, iterations: 0, error: Infinity};
        }

        const startTime = performance.now();
        
        // 各セグメントの長さを計算
        const segmentLengths = [];
        for (let i = 0; i < joints.length - 1; i++) {
            const length = BABYLON.Vector3.Distance(joints[i].position, joints[i + 1].position);
            segmentLengths.push(length);
        }

        // チェーン全体の長さ
        const totalLength = segmentLengths.reduce((sum, length) => sum + length, 0);
        const distanceToTarget = BABYLON.Vector3.Distance(joints[0].position, targetPosition);

        // 到達可能性チェック
        if (distanceToTarget > totalLength) {
            // 目標が到達範囲外の場合、最大伸長位置を計算
            this.stretchToTarget(joints, targetPosition, segmentLengths);
            return {solved: false, iterations: 0, error: distanceToTarget - totalLength};
        }

        // CCD メインループ
        let iterations = 0;
        let currentError = Infinity;

        for (iterations = 0; iterations < this.maxIterations; iterations++) {
            let hasChanged = false;

            // 末端から根元に向かって各関節を調整
            for (let i = joints.length - 1; i >= 0; i--) {
                const currentJoint = joints[i];
                const endEffector = joints[joints.length - 1];
                
                // 現在の関節から末端への方向
                const toEndEffector = endEffector.position.subtract(currentJoint.position);
                
                // 現在の関節から目標への方向
                const toTarget = targetPosition.subtract(currentJoint.position);
                
                // 両方向が十分な長さを持つかチェック
                if (toEndEffector.length() < 0.001 || toTarget.length() < 0.001) {
                    continue;
                }

                toEndEffector.normalize();
                toTarget.normalize();

                // 回転軸と角度を計算
                const rotationAxis = BABYLON.Vector3.Cross(toEndEffector, toTarget);
                const rotationAngle = Math.acos(BABYLON.Scalar.Clamp(
                    BABYLON.Vector3.Dot(toEndEffector, toTarget), -1, 1));

                // 微小な角度変化は無視
                if (Math.abs(rotationAngle) < 0.001) {
                    continue;
                }

                // 回転軸が十分な長さを持つかチェック
                if (rotationAxis.length() < 0.001) {
                    continue;
                }

                rotationAxis.normalize();
                hasChanged = true;

                // 回転クォータニオンを作成
                const rotation = BABYLON.Quaternion.RotationAxis(rotationAxis, rotationAngle);

                // この関節より先の全ての関節を回転
                for (let j = i + 1; j < joints.length; j++) {
                    const relativePos = joints[j].position.subtract(currentJoint.position);
                    const rotatedPos = relativePos.applyRotationQuaternion(rotation);
                    joints[j].position = currentJoint.position.add(rotatedPos);
                }

                // 関節制約を適用
                this.applyJointConstraints(joints);

                // セグメント長を復元
                this.restoreSegmentLengths(joints, segmentLengths);

                // 姿勢制御: エンドエフェクタの向きも考慮
                if (i === joints.length - 2 && this.orientationWeight > 0) {
                    this.applyOrientationControl(joints, targetRotation);
                }
            }

            // 収束判定
            currentError = BABYLON.Vector3.Distance(joints[joints.length - 1].position, targetPosition);
            if (currentError < this.tolerance || !hasChanged) {
                break;
            }
        }

        // 末端の姿勢を目標姿勢に合わせる
        this.applyEndEffectorOrientation(joints[joints.length - 1], targetRotation);

        const processingTime = performance.now() - startTime;
        
        return {
            solved: currentError < this.tolerance,
            iterations: iterations + 1,
            error: currentError,
            processingTime: processingTime
        };
    }

    /**
     * セグメント長を復元
     */
    restoreSegmentLengths(joints, segmentLengths) {
        for (let i = 0; i < joints.length - 1; i++) {
            const direction = joints[i + 1].position.subtract(joints[i].position);
            const currentLength = direction.length();
            
            if (currentLength > 0.001) {
                const targetLength = segmentLengths[i];
                direction.normalize();
                joints[i + 1].position = joints[i].position.add(direction.scale(targetLength));
            }
        }
    }

    /**
     * 姿勢制御: エンドエフェクタの向きを考慮した調整
     */
    applyOrientationControl(joints, targetRotation) {
        if (joints.length < 3) return;

        const endIndex = joints.length - 1;
        const prevIndex = endIndex - 1;
        const prev2Index = endIndex - 2;

        // 目標向きのベクトルを作成
        const targetQuat = BABYLON.Quaternion.FromEulerAngles(
            targetRotation.x * Math.PI / 180,
            targetRotation.y * Math.PI / 180,
            targetRotation.z * Math.PI / 180
        );
        const targetDirection = new BABYLON.Vector3(1, 0, 0).applyRotationQuaternion(targetQuat);

        // 現在のエンドエフェクタの向き
        const currentDirection = joints[endIndex].position.subtract(joints[prevIndex].position);
        if (currentDirection.length() < 0.001) return;
        currentDirection.normalize();

        // 向きの差を計算
        const orientationError = BABYLON.Vector3.Cross(currentDirection, targetDirection);
        if (orientationError.length() < 0.001) return;

        // 前腕の関節を調整して向きを補正
        const correctionAxis = orientationError.normalize();
        const correctionAngle = Math.asin(BABYLON.Scalar.Clamp(orientationError.length(), -1, 1)) * this.orientationWeight;

        if (Math.abs(correctionAngle) > 0.001) {
            const correctionRotation = BABYLON.Quaternion.RotationAxis(correctionAxis, correctionAngle);
            
            // 前腕から先を回転
            for (let j = prevIndex; j < joints.length; j++) {
                if (j === prev2Index) continue; // 肘の位置は固定
                const relativePos = joints[j].position.subtract(joints[prev2Index].position);
                const rotatedPos = relativePos.applyRotationQuaternion(correctionRotation);
                joints[j].position = joints[prev2Index].position.add(rotatedPos);
            }
        }
    }

    /**
     * 目標が到達範囲外の場合の処理
     */
    stretchToTarget(joints, targetPosition, segmentLengths) {
        const direction = targetPosition.subtract(joints[0].position).normalize();
        
        for (let i = 1; i < joints.length; i++) {
            joints[i].position = joints[i - 1].position.add(direction.scale(segmentLengths[i - 1]));
        }
    }

    /**
     * 関節制約を適用
     */
    applyJointConstraints(joints) {
        for (let i = 1; i < joints.length; i++) {
            const bone = joints[i].bone;
            if (!bone) continue;

            const tNode = bone.getTransformNode();
            if (!tNode) continue;

            let rot = tNode.rotationQuaternion || BABYLON.Quaternion.Identity();

            // クォータニオン → オイラー角（ラジアン）
            let euler = rot.toEulerAngles();

            // ボーンごとの可動域制限
            if (bone.name.includes("Spine2")) {
                // 上下: ±10°
                const maxTilt = BABYLON.Tools.ToRadians(10);
                euler.x = BABYLON.Scalar.Clamp(euler.x, -maxTilt, maxTilt);

                // 左右ひねり（Y軸）: ±15°
                const maxTwistY = BABYLON.Tools.ToRadians(15);
                euler.y = BABYLON.Scalar.Clamp(euler.y, -maxTwistY, maxTwistY);

                // 回旋（Z軸）: ±10°
                const maxTwistZ = BABYLON.Tools.ToRadians(10);
                euler.z = BABYLON.Scalar.Clamp(euler.z, -maxTwistZ, maxTwistZ);

                rot = BABYLON.Quaternion.FromEulerAngles(euler.x, euler.y, euler.z);
            }
            if (bone.name.includes("LeftShoulder")) {
                // 上下（X軸）: 上げ最大 45°, 下げ最大 15°
                const maxUp = BABYLON.Tools.ToRadians(45);
                const maxDown = BABYLON.Tools.ToRadians(15);
                euler.x = BABYLON.Scalar.Clamp(euler.x, -maxDown, maxUp);

                // 前後（Y軸）: 前突15°, 後退15°
                const maxForward = BABYLON.Tools.ToRadians(15);
                const maxBack = BABYLON.Tools.ToRadians(15);
                euler.y = BABYLON.Scalar.Clamp(euler.y, -maxBack, maxForward);

                // 回旋（Z軸）: ±15°
                const maxTwist = BABYLON.Tools.ToRadians(15);
                euler.z = BABYLON.Scalar.Clamp(euler.z, -maxTwist, maxTwist);

                // 腕が前に出ているとき、肩を少し上げる補正
                const forwardLift = BABYLON.Scalar.Clamp(euler.y / BABYLON.Tools.ToRadians(15), -1, 1);
                euler.x += forwardLift * BABYLON.Tools.ToRadians(3);

                rot = BABYLON.Quaternion.FromEulerAngles(euler.x, euler.y, euler.z);
            }
            if (bone.name.includes("LeftArm")) {
                euler.x = BABYLON.Scalar.Clamp(euler.x, BABYLON.Tools.ToRadians(-45), BABYLON.Tools.ToRadians(180));
                euler.y = BABYLON.Scalar.Clamp(euler.y, BABYLON.Tools.ToRadians(0), BABYLON.Tools.ToRadians(180));
                euler.z = BABYLON.Scalar.Clamp(euler.z, BABYLON.Tools.ToRadians(-90), BABYLON.Tools.ToRadians(90));
            }
            if (bone.name.includes("LeftForeArm")) {
                euler.x = BABYLON.Scalar.Clamp(euler.x, BABYLON.Tools.ToRadians(0), BABYLON.Tools.ToRadians(150));
                euler.z = BABYLON.Scalar.Clamp(euler.z, BABYLON.Tools.ToRadians(-90), BABYLON.Tools.ToRadians(90));
            }
            if (bone.name.includes("LeftHand")) {
                euler.x = BABYLON.Scalar.Clamp(euler.x, BABYLON.Tools.ToRadians(-60), BABYLON.Tools.ToRadians(60));
                euler.y = BABYLON.Scalar.Clamp(euler.y, BABYLON.Tools.ToRadians(-20), BABYLON.Tools.ToRadians(30));
            }

            // オイラー角 → クォータニオンに戻す
            tNode.rotationQuaternion = BABYLON.Quaternion.FromEulerAngles(euler.x, euler.y, euler.z);
        }
    }

    /**
     * 関節角度制限（CCD専用：より細かい制御）
     */
    constrainJointAngle(prevJoint, currentJoint, nextJoint, jointIndex) {
        const bone = currentJoint.bone;
        if (!bone) return;

        // ボーン名から制約を取得
        let maxAngle = Math.PI; // デフォルト値
        
        if (bone.name.includes('Shoulder')) {
            maxAngle = Math.PI * 0.8; // 144度
        } else if (bone.name.includes('Arm') && !bone.name.includes('ForeArm')) {
            maxAngle = Math.PI * 0.9; // 162度
        } else if (bone.name.includes('ForeArm')) {
            maxAngle = Math.PI * 0.75; // 135度（肘の制限）
        }

        // 現在の関節角度を計算
        const v1 = prevJoint.position.subtract(currentJoint.position).normalize();
        const v2 = nextJoint.position.subtract(currentJoint.position).normalize();
        
        const angle = Math.acos(BABYLON.Scalar.Clamp(BABYLON.Vector3.Dot(v1, v2), -1, 1));
        
        // 制約適用
        if (angle > maxAngle) {
            const axis = BABYLON.Vector3.Cross(v1, v2).normalize();
            const correctionAngle = angle - maxAngle;
            
            // 次の関節位置を修正
            const rotation = BABYLON.Quaternion.RotationAxis(axis, -correctionAngle * 0.5);
            const relativePos = nextJoint.position.subtract(currentJoint.position);
            const rotatedPos = relativePos.applyRotationQuaternion(rotation);
            nextJoint.position = currentJoint.position.add(rotatedPos);
        }
    }

    /**
     * 末端の姿勢を目標姿勢に設定
     */
    applyEndEffectorOrientation(endJoint, targetRotation) {
        if (!endJoint.bone) return;

        const targetQuat = BABYLON.Quaternion.FromEulerAngles(
            targetRotation.x * Math.PI / 180,
            targetRotation.y * Math.PI / 180,
            targetRotation.z * Math.PI / 180
        );

        const tNode = endJoint.bone.getTransformNode();
        if (!tNode) return;

        if (!tNode.rotationQuaternion) {
            tNode.rotationQuaternion = targetQuat.clone();
        } else {
            // CCD結果に対して20%だけ目標姿勢をブレンド
            tNode.rotationQuaternion = BABYLON.Quaternion.Slerp(
                tNode.rotationQuaternion,
                targetQuat,
                0.80
            );
        }
    }
}

class ArmIKController {
    constructor(scene) {
        this.scene = scene;
        this.skeleton = null;
        this.bones = {};
        this.ikChain = [];
        this.ccdSolver = new CCDSolver(); // FABRIKからCCDに変更
        
        // 目標設定
        this.targetPosition = new BABYLON.Vector3(-0.5, 1.2, 0.5);
        this.targetRotation = new BABYLON.Vector3(0, 0, 0);
        this.targetMesh = null;
        
        // デバッグ用
        this.debugMeshes = [];
        this.stats = {
            lastSolveTime: 0,
            lastIterations: 0,
            lastError: 0,
            solved: false
        };
    }

    /**
     * スケルトンからボーンを初期化
     */
    initializeBones(skeleton) {
        this.skeleton = skeleton;
        
        const boneNames = [
            'LeftShoulder',
            'LeftArm',
            'LeftForeArm',
            'LeftHand'
        ];

        boneNames.forEach(boneName => {
            const bone = skeleton.bones.find(b => b.name === boneName);
            if (bone) {
                this.bones[boneName] = bone;
            } else {
                console.warn(`ボーンが見つかりません: ${boneName}`);
            }
        });

        console.log('初期化されたボーン:', Object.keys(this.bones));
        
        this.setupIKChain();
        this.createTargetMesh();
        this.createDebugVisualization();

        // ===== バインドポーズの情報を保存 =====
        // 各ボーンのローカル位置（TransformNode.position）と回転（rotationQuaternion）を記録
        this.bindPosePositions = {};   // ローカル座標での位置（親基準）
        this.bindPoseRotations = {};   // バインド時の回転
        Object.values(this.bones).forEach(bone => {
            const tNode = bone.getTransformNode();
            if (tNode) {
                // positionは TransformNode のローカル位置（親基準）として保存
                this.bindPosePositions[bone.name] = tNode.position.clone();
                // rotationQuaternion が無ければ単位クォータニオンを保存
                this.bindPoseRotations[bone.name] = (tNode.rotationQuaternion ? tNode.rotationQuaternion.clone() : BABYLON.Quaternion.Identity());
            }
        });
        // =====================================

        // originalDirections はバインドポーズを使って記録（下の関数でも呼べます）
        this.recordOriginalBoneDirections();

        document.getElementById('loadingStatus').textContent = 'モデル読み込み完了';
        setTimeout(() => {
            document.getElementById('loadingStatus').style.display = 'none';
        }, 1000);

        Object.entries(this.bones).forEach(([name, bone]) => {
            const tNode = bone.getTransformNode();
            console.log(name, 'parent -> ', tNode && tNode.parent ? tNode.parent.name : 'null');
        });
    }

    recordOriginalBoneDirections() {
        this.originalDirections = {};

        if (!this.ikChain || this.ikChain.length < 2) return;

        console.log("=== 初期ローカル軸方向の記録開始 ===");

        for (let i = 0; i < this.ikChain.length - 1; i++) {
            const currentJoint = this.ikChain[i];
            const nextJoint = this.ikChain[i + 1];

            const currentName = currentJoint.bone.name;
            const nextName = nextJoint.bone.name;

            // bindPosePositions は initializeBones() で保存済み（親基準のローカル位置）
            const localCurrent = this.bindPosePositions[currentName];
            const localNext = this.bindPosePositions[nextName];

            if (!localCurrent || !localNext) {
                console.warn("bindPosePositions が未記録です:", currentName, nextName);
                continue;
            }

            // 親基準のローカル方向（子 - 親）
            const dir = localNext.subtract(localCurrent).normalize();

            // 自動反転補正（モデルにより長手方向が逆の場合があるため）
            // マイナーなヒューリスティック：World方向との符号を見て反転が必要なら反転する
            const tNode = currentJoint.bone.getTransformNode();
            if (tNode) {
                const parentWorld = tNode.parent ? tNode.parent.getWorldMatrix() : BABYLON.Matrix.Identity();
                // バインドポーズでのワールド方向（親ワールド適用）
                const worldBindDir = BABYLON.Vector3.TransformNormal(dir, parentWorld).normalize();
                // 現在のワールド方向（IK初期値または現在位置から）
                const worldCurDir = nextJoint.position.subtract(currentJoint.position).normalize();

                if (BABYLON.Vector3.Dot(worldBindDir, worldCurDir) < 0) {
                    dir.scaleInPlace(-1); // 反転して記録
                    console.log(`originalDirection auto-flipped for ${currentName}`);
                }
            }

            this.originalDirections[currentName] = dir;

            console.log(
                `ボーン: ${currentName}`,
                `ローカル方向(親基準): (${dir.x.toFixed(3)}, ${dir.y.toFixed(3)}, ${dir.z.toFixed(3)})`
            );
        }

        console.log("=== 初期ローカル軸方向の記録終了 ===");
    }

    /**
     * IKチェーンを設定
     */
    setupIKChain() {
        this.ikChain = [];
        
        const boneOrder = ['LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand'];
        
        boneOrder.forEach(boneName => {
            if (this.bones[boneName]) {
                const tNode = this.bones[boneName].getTransformNode();
                if (!tNode) {
                    console.warn(`ボーン ${boneName} に transformNode がありません`);
                    return;
                }
                const worldPosition = tNode.getAbsolutePosition();

                this.ikChain.push({
                    bone: this.bones[boneName],
                    position: worldPosition.clone(),
                    originalPosition: worldPosition.clone()
                });
            }
        });

        console.log(`IKチェーン設定完了: ${this.ikChain.length}リンク`);
    }

    /**
     * 目標位置表示メッシュを作成
     */
    createTargetMesh() {
        // 目標位置マーカー
        this.targetMesh = BABYLON.MeshBuilder.CreateSphere("ikTarget", {diameter: 0.08}, this.scene);
        const targetMaterial = new BABYLON.StandardMaterial("targetMat", this.scene);
        targetMaterial.diffuseColor = new BABYLON.Color3(1, 0.2, 0.2);
        targetMaterial.emissiveColor = new BABYLON.Color3(0.3, 0.1, 0.1);
        targetMaterial.specularColor = new BABYLON.Color3(0, 0, 0);
        this.targetMesh.material = targetMaterial;
        
        // 目標方向表示
        const orientationMesh = BABYLON.MeshBuilder.CreateBox("targetOrientation", 
            {width: 0.15, height: 0.03, depth: 0.03}, this.scene);
        orientationMesh.parent = this.targetMesh;
        orientationMesh.position.x = 0.08;
        const orientMaterial = new BABYLON.StandardMaterial("orientMat", this.scene);
        orientMaterial.diffuseColor = new BABYLON.Color3(0.2, 1, 0.2);
        orientMaterial.emissiveColor = new BABYLON.Color3(0.1, 0.3, 0.1);
        orientationMesh.material = orientMaterial;
        
        this.updateTargetMesh();
    }

    /**
     * デバッグ可視化を作成
     */
    createDebugVisualization() {
        // ボーン位置表示
        this.ikChain.forEach((joint, index) => {
            const marker = BABYLON.MeshBuilder.CreateSphere(`joint_${index}`, {diameter: 0.1}, this.scene);
            const material = new BABYLON.StandardMaterial(`jointMat_${index}`, this.scene);
            material.diffuseColor = new BABYLON.Color3(0.2, 0.8, 1);
            material.emissiveColor = new BABYLON.Color3(0.1, 0.2, 0.3);
            marker.material = material;
            
            this.debugMeshes.push(marker);
        });

        // ボーン接続線
        for (let i = 0; i < this.ikChain.length - 1; i++) {
            const line = BABYLON.MeshBuilder.CreateLines(`connection_${i}`, {
                points: [this.ikChain[i].position, this.ikChain[i + 1].position]
            }, this.scene);
            line.color = new BABYLON.Color3(1, 1, 0.2);
            this.debugMeshes.push(line);
        }
    }

    /**
     * 目標メッシュの位置と向きを更新
     */
    updateTargetMesh() {
        if (this.targetMesh) {
            this.targetMesh.position = this.targetPosition.clone();
            this.targetMesh.rotation = new BABYLON.Vector3(
                this.targetRotation.x * Math.PI / 180,
                this.targetRotation.y * Math.PI / 180,
                this.targetRotation.z * Math.PI / 180
            );
        }
    }

    /**
     * デバッグ可視化を更新
     */
    updateDebugVisualization() {
        this.ikChain.forEach((joint, index) => {
            if (this.debugMeshes[index]) {
                this.debugMeshes[index].position = joint.position.clone();
            }
        });

        // 接続線を更新
        for (let i = 0; i < this.ikChain.length - 1; i++) {
            const lineIndex = this.ikChain.length + i;
            if (this.debugMeshes[lineIndex]) {
                this.debugMeshes[lineIndex].dispose();
                const line = BABYLON.MeshBuilder.CreateLines(`connection_${i}`, {
                    points: [this.ikChain[i].position, this.ikChain[i + 1].position]
                }, this.scene);
                line.color = new BABYLON.Color3(1, 1, 0.2);
                this.debugMeshes[lineIndex] = line;
            }
        }
    }

    /**
     * IK制御メイン更新関数
     */
    updateIK(targetPosition, targetRotation) {
        if (this.ikChain.length < 2) {
            console.warn('IKチェーンが不完全です');
            return;
        }

        this.targetPosition = targetPosition.clone();
        this.targetRotation = targetRotation.clone();
        this.updateTargetMesh();

        // 現在のボーン位置を更新
        this.updateChainPositions();

        // CCDでIK解を計算
        const result = this.ccdSolver.solve(
            this.ikChain, 
            this.targetPosition, 
            this.targetRotation
        );

        // 計算結果をボーンに適用
        this.applyIKToSkeleton();

        // 統計情報更新
        this.stats = {
            lastSolveTime: result.processingTime,
            lastIterations: result.iterations,
            lastError: result.error,
            solved: result.solved
        };

        // UI更新
        this.updateUI();
        
        // デバッグ可視化更新
        this.updateDebugVisualization();
    }

    /**
     * 現在のボーン位置をIKチェーンに反映
     */
    updateChainPositions() {
        this.ikChain.forEach(joint => {
            const tNode = joint.bone.getTransformNode();
            if (tNode) {
                joint.position = tNode.getAbsolutePosition().clone();
            }
        });
    }

    /**
     * IK結果をスケルトンに適用
     */
    applyIKToSkeleton(iterations = 3) {
        if (!this.skeleton) return;

        for (let iter = 0; iter < iterations; iter++) {
            for (let i = 0; i < this.ikChain.length - 1; i++) {
                const currentJoint = this.ikChain[i];
                const nextJoint = this.ikChain[i + 1];
                const currentBone = currentJoint.bone;
                const currentName = currentBone.name;
                const tNode = currentBone.getTransformNode();
                if (!tNode) continue;

                // 親ワールド行列
                const parentWorld = tNode.parent ? tNode.parent.getWorldMatrix() : BABYLON.Matrix.Identity();
                const invParentWorld = BABYLON.Matrix.Invert(parentWorld);

                // CCD結果の方向（ローカル）
                const targetDirLocal = BABYLON.Vector3.TransformNormal(
                    nextJoint.position.subtract(currentJoint.position).normalize(),
                    invParentWorld
                ).normalize();

                const originalDirLocal = this.originalDirections[currentName];
                if (!originalDirLocal) continue;

                // 回転デルタ
                const deltaQuat = new BABYLON.Quaternion();
                BABYLON.Quaternion.FromUnitVectorsToRef(originalDirLocal, targetDirLocal, deltaQuat);

                const bindRot = this.bindPoseRotations[currentName] || BABYLON.Quaternion.Identity();
                const desiredQuat = deltaQuat.multiply(bindRot);

                // 肩はブレンド適用
                if (currentName.toLowerCase().includes('shoulder')) {
                    const shoulderBlend = 0.40;
                    const blended = BABYLON.Quaternion.Slerp(bindRot, desiredQuat, shoulderBlend);
                    tNode.rotationQuaternion = blended;
                } else {
                    tNode.rotationQuaternion = desiredQuat;
                }

                // 位置はバインド維持
                const bindPos = this.bindPosePositions[currentName];
                if (bindPos) tNode.position.copyFrom(bindPos);

                // 安定化（正規化＋丸め）
                tNode.rotationQuaternion.normalize();
                tNode.position.x = Math.fround(tNode.position.x);
                tNode.position.y = Math.fround(tNode.position.y);
                tNode.position.z = Math.fround(tNode.position.z);

                // 以下を含むとなぜか精度が安定する
                // console.log(
                //     "IK Joint Pos:", this.ikChain[i].position.toString(),
                //     "Bone Abs Pos:", tNode.getAbsolutePosition().toString()
                // );
                this.ikChain[i].position;
                tNode.getAbsolutePosition();
            }

            // 親の姿勢を確定 → 次の反復で子が最新姿勢を参照できる
            this.skeleton.computeAbsoluteTransforms();
        }
    }

    /**
     * UI統計情報を更新
     */
    updateUI() {
      const err = (typeof this.stats.lastError === 'number') ? this.stats.lastError.toFixed(3) + 'm' : '-';
      const iter = (typeof this.stats.lastIterations === 'number') ? this.stats.lastIterations.toString() : '-';
      const time = (typeof this.stats.lastSolveTime === 'number') ? this.stats.lastSolveTime.toFixed(2) + 'ms' : '-';

      document.getElementById('convergenceStatus').textContent = 
          this.stats.solved ? '収束済み' : '計算中';
      document.getElementById('positionError').textContent = err;
      document.getElementById('iterationCount').textContent = iter;
      document.getElementById('processingTime').textContent = time;
    }
}

// Babylon.js シーンセットアップ
const canvas = document.getElementById("renderCanvas");
const engine = new BABYLON.Engine(canvas, true, {antialias: true});
const scene = new BABYLON.Scene(engine);

// カメラ設定
const camera = new BABYLON.ArcRotateCamera("camera", -Math.PI / 2, Math.PI / 2.5, 4, new BABYLON.Vector3(0, 1, 0), scene);
camera.attachControl(canvas, true);
camera.setTarget(new BABYLON.Vector3(0, 1, 0));

// ライト設定
const hemisphericLight = new BABYLON.HemisphericLight("hemiLight", new BABYLON.Vector3(0, 1, 0), scene);
hemisphericLight.intensity = 0.6;

const directionalLight = new BABYLON.DirectionalLight("dirLight", new BABYLON.Vector3(-0.5, -1, -0.5), scene);
directionalLight.intensity = 0.5;

// 環境設定
scene.createDefaultSkybox(scene.environmentTexture, true, 1000);

// IKコントローラー初期化
const ikController = new ArmIKController(scene);

// モデル読み込み
function loadAvatarModel() {
    // 実際のAvaturnモデルを読み込む
    const modelPath = "models/";
    const modelFile = "model.glb";
    
    BABYLON.SceneLoader.ImportMesh("", modelPath, modelFile, scene, 
        (meshes, particleSystems, skeletons) => {
    // BABYLON.SceneLoader.ImportMesh("", "https://assets.babylonjs.com/meshes/", "Dude.babylon", scene, (meshes, _, skeletons) => {
            if (skeletons.length > 0) {
                console.log("スケルトン読み込み成功:", skeletons[0].name);
                console.log("ボーン数:", skeletons[0].bones.length);
                
                // ボーン名をログ出力（デバッグ用）
                // skeletons[0].bones.forEach(bone => {
                //     console.log("ボーン:", bone.name);
                // });
                
                ikController.initializeBones(skeletons[0]);
                // ikController.recordOriginalBoneDirections();
                
                // モデルのスケーリングと位置調整
                meshes.forEach(mesh => {
                    if (mesh.geometry) {
                        mesh.scaling = new BABYLON.Vector3(1, 1, 1);
                        mesh.position = new BABYLON.Vector3(0, 0, 0);
                    }

                    // console.log(mesh.name, mesh.skeleton); //
                });
            } else {
                console.error("スケルトンが見つかりません");
                document.getElementById('loadingStatus').innerHTML = 
                    '<div class="error">エラー: スケルトンが見つかりません</div>';
            }
        },
        (progress) => {
            const percentage = Math.round((progress.loaded / progress.total) * 100);
            document.getElementById('loadingStatus').textContent = 
                `モデル読み込み中... ${percentage}%`;
        },
        (error) => {
            console.error("モデル読み込みエラー:", error);
            document.getElementById('loadingStatus').innerHTML = 
                '<div class="error">エラー: モデルの読み込みに失敗しました<br>' + 
                'models/model.glb が存在することを確認してください</div>';
            
            // デモ用の簡単なモデルを作成
            createDemoModel();
        }
    );
}

function createDemoModel() {
    console.log("デモモデルを作成中...");

    const body = BABYLON.MeshBuilder.CreateBox("body", {width: 0.4, height: 0.8, depth: 0.2}, scene);
    body.position.y = 0.4;

    const skeleton = new BABYLON.Skeleton("demoSkeleton", "demoSkeleton", scene);

    // TransformNode付きボーンを作成するヘルパー
    const createBoneWithNode = (name, parentBone, position) => {
        const bone = new BABYLON.Bone(name, skeleton, parentBone);
        bone.setPosition(position, BABYLON.Space.LOCAL);

        const tNode = new BABYLON.TransformNode(name + "_node", scene);
        tNode.position = position;
        bone.linkTransformNode(tNode);

        return bone;
    };

    const rootBone = createBoneWithNode("Root", null, new BABYLON.Vector3(0, 0, 0));
    const leftShoulder = createBoneWithNode("LeftShoulder", rootBone, new BABYLON.Vector3(-0.2, 0.6, 0));
    const leftArm = createBoneWithNode("LeftArm", leftShoulder, new BABYLON.Vector3(-0.25, 0, 0));
    const leftForeArm = createBoneWithNode("LeftForeArm", leftArm, new BABYLON.Vector3(-0.25, 0, 0));
    const leftHand = createBoneWithNode("LeftHand", leftForeArm, new BABYLON.Vector3(-0.15, 0, 0));

    // 頂点バインディング（全頂点をRootに100%）
    const vertexCount = body.getTotalVertices();
    const matricesIndices = [];
    const matricesWeights = [];
    for (let i = 0; i < vertexCount; i++) {
        matricesIndices.push(0, 0, 0, 0); // 全てRootボーン
        matricesWeights.push(1, 0, 0, 0); // Rootに100%
        // matricesIndices.push(0, 1, 2, 3); 
        // matricesWeights.push(0.4, 0.3, 0.2, 0.1);
    }
    body.setVerticesData(BABYLON.VertexBuffer.MatricesIndicesKind, matricesIndices);
    body.setVerticesData(BABYLON.VertexBuffer.MatricesWeightsKind, matricesWeights);

    // スケルトンをバインド
    body.skeleton = skeleton;
    skeleton.prepare(); // bind pose 設定

    // マテリアル
    const material = new BABYLON.StandardMaterial("bodyMat", scene);
    material.diffuseColor = new BABYLON.Color3(0.8, 0.6, 0.4);
    body.material = material;

    ikController.initializeBones(skeleton);
}

// UI制御関数
function setupUI() {
    const sliderConfigs = [
        {id: 'targetPosX', suffix: 'm'},
        {id: 'targetPosY', suffix: 'm'},
        {id: 'targetPosZ', suffix: 'm'},
        {id: 'targetRotX', suffix: '°'},
        {id: 'targetRotY', suffix: '°'},
        {id: 'targetRotZ', suffix: '°'},
        {id: 'shoulderConstraint', suffix: '%', multiplier: 100},
        {id: 'elbowConstraint', suffix: '%', multiplier: 100}
    ];
    
    sliderConfigs.forEach(config => {
        const slider = document.getElementById(config.id);
        const valueSpan = document.getElementById(config.id + 'Value');
        
        if (slider && valueSpan) {
            slider.addEventListener('input', (e) => {
                let value = parseFloat(e.target.value);
                
                if (config.multiplier) {
                    const displayValue = Math.round(value * config.multiplier);
                    valueSpan.textContent = displayValue + config.suffix;
                } else {
                    if (config.suffix === 'm') {
                        valueSpan.textContent = value.toFixed(2) + config.suffix;
                    } else {
                        valueSpan.textContent = Math.round(value) + config.suffix;
                    }
                }
                
                // 制約値更新
                if (config.id === 'shoulderConstraint') {
                    ikController.ccdSolver.jointConstraints.shoulder = value;
                } else if (config.id === 'elbowConstraint') {
                    ikController.ccdSolver.jointConstraints.elbow = value;
                } else {
                    // IK目標更新
                    updateIKTarget();
                }
            });
        }
    });
}

function updateIKTarget() {
    const position = new BABYLON.Vector3(
        parseFloat(document.getElementById('targetPosX').value),
        parseFloat(document.getElementById('targetPosY').value),
        parseFloat(document.getElementById('targetPosZ').value)
    );
    
    const rotation = new BABYLON.Vector3(
        parseFloat(document.getElementById('targetRotX').value),
        parseFloat(document.getElementById('targetRotY').value),
        parseFloat(document.getElementById('targetRotZ').value)
    );
    
    ikController.updateIK(position, rotation);
}

function resetTarget() {
    // スライダーを初期値にリセット
    const resetValues = {
        'targetPosX': {value: -0.5, display: '-0.50m'},
        'targetPosY': {value: 1.2, display: '1.20m'},
        'targetPosZ': {value: 0.5, display: '0.50m'},
        'targetRotX': {value: 0, display: '0°'},
        'targetRotY': {value: 0, display: '0°'},
        'targetRotZ': {value: 0, display: '0°'},
        'shoulderConstraint': {value: 0.8, display: '80%'},
        'elbowConstraint': {value: 0.9, display: '90%'}
    };
    
    Object.entries(resetValues).forEach(([id, config]) => {
        const slider = document.getElementById(id);
        const valueSpan = document.getElementById(id + 'Value');
        
        if (slider && valueSpan) {
            slider.value = config.value;
            valueSpan.textContent = config.display;
        }
    });
    
    // IK目標をリセット
    updateIKTarget();
}

// アニメーションループ
function animate() {
    // 継続的なIK更新は必要に応じて実装
    // 現在は手動更新のみ
}

// レンダリングループ
engine.runRenderLoop(() => {
    animate();
    scene.render();
});

// リサイズ対応
window.addEventListener("resize", () => {
    engine.resize();
});

// 初期化実行
document.addEventListener('DOMContentLoaded', () => {
    setupUI();
    loadAvatarModel();
});

// グローバル関数エクスポート
window.resetTarget = resetTarget;
window.updateIKTarget = updateIKTarget;