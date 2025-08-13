# Bitwise operations for efficient circuit evaluation
from typing import Dict, List, Tuple, Optional
from config import PRIMITIVES, LAZY_EVAL_SAMPLES, MATCH_THRESHOLD
from target_functions import TARGET_FUNCTIONS


# Global bitset cache for preprocessed data
BITSET_CACHE = {
    'target_functions': {},  # func_name -> {'inputs': int, 'outputs': int, 'bitsets': List[int]}
    'primitives': {},        # primitive_id -> {'inputs': int, 'outputs': int, 'bitsets': List[int]}
    'io_mapping': {},        # (inputs, outputs) -> [func_name1, func_name2, ...]
    'max_inputs': 0
}


def bit_inputs(n: int):
    """Generate bit columns for n inputs"""
    L = 1 << n
    cols = []
    for i in range(n):
        col = 0
        block = 1 << i
        bit = 0
        pos = 0
        while pos < L:
            run = block
            if bit:
                col |= ((1 << run) - 1) << pos
            bit ^= 1
            pos += run
        cols.append(col)
    FULL = (1 << L) - 1  # mask for ~
    return cols, FULL, L


def to_lut(truth_table, k, m):
    """Convert truth table to lookup table format"""
    lut = [0] * (1 << k)
    for inp, outp in truth_table.items():
        p = 0
        for j, b in enumerate(inp):
            p |= (b & 1) << j
        v = 0
        for q, b in enumerate(outp):
            v |= (b & 1) << q
        lut[p] = v
    return lut


def apply_lut_bitset(in_cols, lut, m, FULL):
    """Apply lookup table using bitset operations"""
    k = len(in_cols)
    outs = [0] * m
    for p in range(1 << k):
        mask = FULL
        for j, bj in enumerate(in_cols):
            mask &= bj if ((p >> j) & 1) else (~bj & FULL)
            if mask == 0:  # early break if impossible
                break
        if mask == 0:
            continue
        v = lut[p]
        for q in range(m):
            if (v >> q) & 1:
                outs[q] |= mask
    return outs


def preprocess_truth_tables_to_bitsets() -> None:
    """Preprocess all target functions and primitives into bitsets for fast evaluation"""
    global BITSET_CACHE
    
    # Find maximum inputs across all functions
    max_inputs = 0
    for func_data in TARGET_FUNCTIONS.values():
        max_inputs = max(max_inputs, func_data['inputs'])
    for prim_data in PRIMITIVES.values():
        max_inputs = max(max_inputs, prim_data['inputs'])
    
    BITSET_CACHE['max_inputs'] = max_inputs
    
    # Build IO mapping for fast lookup
    io_mapping = {}
    
    # Preprocess target functions
    for func_name, func_data in TARGET_FUNCTIONS.items():
        num_inputs = func_data['inputs']
        num_outputs = func_data['outputs']
        truth_table = func_data['truth_table']
        
        # Add to IO mapping
        io_key = (num_inputs, num_outputs)
        if io_key not in io_mapping:
            io_mapping[io_key] = []
        io_mapping[io_key].append(func_name)
        
        # Create bitsets for each output pin
        output_bitsets = []
        for output_pin in range(num_outputs):
            bitset = 0
            for input_combo, output_combo in truth_table.items():
                # Convert input combination to bit position
                bit_pos = 0
                for i, val in enumerate(input_combo):
                    bit_pos |= val << i
                
                # Set bit if this output pin is 1
                if output_combo[output_pin] == 1:
                    bitset |= 1 << bit_pos
            
            output_bitsets.append(bitset)
        
        BITSET_CACHE['target_functions'][func_name] = {
            'inputs': num_inputs,
            'outputs': num_outputs,
            'bitsets': output_bitsets
        }
    
    # Store IO mapping
    BITSET_CACHE['io_mapping'] = io_mapping
    
    # Preprocess primitives
    for prim_id, prim_data in PRIMITIVES.items():
        num_inputs = prim_data['inputs']
        num_outputs = prim_data['outputs']
        truth_table = prim_data['truth_table']
        
        # Create bitsets for each output pin
        output_bitsets = []
        for output_pin in range(num_outputs):
            bitset = 0
            for input_combo, output_combo in truth_table.items():
                # Convert input combination to bit position
                bit_pos = 0
                for i, val in enumerate(input_combo):
                    bit_pos |= val << i
                
                # Set bit if this output pin is 1
                if output_combo[output_pin] == 1:
                    bitset |= 1 << bit_pos
            
            output_bitsets.append(bitset)
        
        BITSET_CACHE['primitives'][prim_id] = {
            'inputs': num_inputs,
            'outputs': num_outputs,
            'bitsets': output_bitsets
        }


def generate_circuit_truth_table_bitwise(circuit, tech_pool) -> Optional[Tuple[List[int], int]]:
    """Generate complete truth table for a circuit using bitwise operations
    Returns: (output_bitsets, num_inputs) or None if invalid
    """
    try:
        out_cols, n = evaluate_circuit_bitset(circuit, tech_pool)
        return out_cols, n
    except Exception:
        return None


def calculate_match_percentage_bitwise(circuit_bitsets: List[int], target_bitsets: List[int], num_inputs: int) -> float:
    """Calculate percentage match between circuit and target using bitwise operations"""
    if len(circuit_bitsets) != len(target_bitsets):
        return 0.0
    
    total_bits = 2 ** num_inputs
    total_matches = 0
    
    for circuit_bitset, target_bitset in zip(circuit_bitsets, target_bitsets):
        # XOR to find differences, then count matching bits
        diff = circuit_bitset ^ target_bitset
        # Count number of 0 bits (matches) by counting 1 bits in inverted diff
        matches = total_bits - bin(diff).count('1')
        total_matches += matches
    
    total_possible = total_bits * len(target_bitsets)
    return total_matches / total_possible if total_possible > 0 else 0.0


def evaluate_circuit_bitset(circuit, tech_pool) -> Tuple[List[int], int]:
    """Evaluate circuit using bitset operations for maximum performance"""
    from circuit import parse_genome
    
    n, m = circuit.num_inputs, circuit.num_outputs
    in_cols, FULL, L = bit_inputs(n)

    parsed = parse_genome(circuit, tech_pool)
    comps = parsed['components']
    outs = parsed['output_connections']

    node_cols = [[in_cols[i]] for i in range(n)]  # inputs: 1 output each
    lut_cache = {}  # tech_id -> (k,m,lut)

    for func_id, inputs in comps:
        src_cols = [node_cols[node][pin] for (node, pin) in inputs]

        if func_id in PRIMITIVES:
            prim = PRIMITIVES[func_id]
            k, mo = prim['inputs'], prim['outputs']
            key = ('prim', func_id)
            if key not in lut_cache:
                lut_cache[key] = (k, mo, to_lut(prim['truth_table'], k, mo))
            _, mo, lut = lut_cache[key]
            cols = apply_lut_bitset(src_cols, lut, mo, FULL)
        else:
            if func_id not in lut_cache:
                # pull from active or archived
                c = tech_pool.technologies.get(func_id) or tech_pool.archived[func_id]
                truth_table_dict = c.get_truth_table_dict()
                lut_cache[func_id] = (c.num_inputs, c.num_outputs, to_lut(truth_table_dict, c.num_inputs, c.num_outputs))
            _, mo, lut = lut_cache[func_id]
            cols = apply_lut_bitset(src_cols, lut, mo, FULL)

        node_cols.append(cols)

    # final outputs as bit-columns
    return [node_cols[node][pin] for (node, pin) in outs], n


def evaluate_circuit_progressive_bitwise(circuit, func_name: str, tech_pool, num_samples: int = LAZY_EVAL_SAMPLES, bitset_cache: Optional[Dict] = None) -> Tuple[float, Optional[Dict[Tuple[int, ...], Tuple[int, ...]]]]:
    """Progressively evaluate circuit against target function using bitwise operations with early termination"""
    from circuit import generate_circuit_truth_table, calculate_match_percentage
    
    cache = bitset_cache if bitset_cache is not None else BITSET_CACHE
    
    if func_name not in cache['target_functions']:
        # Fallback to original method if not cached
        target_func = TARGET_FUNCTIONS[func_name]
        return evaluate_circuit_progressive_fallback(circuit, target_func['truth_table'], tech_pool, num_samples)
    
    target_data = cache['target_functions'][func_name]
    target_inputs = target_data['inputs']
    target_outputs = target_data['outputs']
    target_bitsets = target_data['bitsets']
    
    # Check if circuit has compatible I/O
    if circuit.num_inputs != target_inputs or circuit.num_outputs != target_outputs:
        return 0.0, None
    
    # For small circuits with few inputs, skip sampling and go straight to full evaluation
    max_combinations = 2 ** target_inputs
    if max_combinations <= num_samples * 2:
        # Generate full truth table using bitwise operations
        circuit_result = generate_circuit_truth_table_bitwise(circuit, tech_pool)
        if circuit_result is None:
            return 0.0, None
        
        circuit_bitsets, _ = circuit_result
        match_percentage = calculate_match_percentage_bitwise(circuit_bitsets, target_bitsets, target_inputs)
        
        # Convert back to dictionary format if match is good enough
        if match_percentage >= MATCH_THRESHOLD:
            truth_table = {}
            for input_combo_int in range(max_combinations):
                input_values = []
                for i in range(target_inputs):
                    input_values.append((input_combo_int >> i) & 1)
                input_tuple = tuple(input_values)
                
                output_values = []
                for output_pin in range(target_outputs):
                    output_val = (circuit_bitsets[output_pin] >> input_combo_int) & 1
                    output_values.append(output_val)
                
                truth_table[input_tuple] = tuple(output_values)
            
            return match_percentage, truth_table
        else:
            return match_percentage, None
    
    # For larger circuits, use sampling
    import random
    from circuit import evaluate_circuit
    
    target_truth_table = TARGET_FUNCTIONS[func_name]['truth_table']
    target_inputs_list: List[Tuple[int, ...]] = list(target_truth_table.keys())
    
    # If we have fewer samples than requested, use all
    actual_samples: int = min(num_samples, len(target_inputs_list))
    
    # Randomly sample input combinations
    sampled_inputs: List[Tuple[int, ...]] = random.sample(target_inputs_list, actual_samples)
    
    matches: int = 0
    evaluated_pairs: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
    
    for input_combo in sampled_inputs:
        try:
            # Evaluate circuit for this input combination
            outputs: List[int] = evaluate_circuit(circuit, input_combo, tech_pool)
            circuit_outputs: Tuple[int, ...] = tuple(outputs)
            evaluated_pairs[input_combo] = circuit_outputs
            
            # Check if it matches target
            expected_outputs: Tuple[int, ...] = target_truth_table[input_combo]
            if circuit_outputs == expected_outputs:
                matches += 1
                
        except Exception:
            # If evaluation fails, circuit is invalid
            return 0.0, None
    
    # Calculate match percentage from sample
    sample_match_percentage: float = matches / actual_samples if actual_samples > 0 else 0.0
    
    # Return early if below threshold
    if sample_match_percentage < MATCH_THRESHOLD:
        return sample_match_percentage, None
    
    # If sample looks promising, generate full truth table using bitwise operations
    circuit_result = generate_circuit_truth_table_bitwise(circuit, tech_pool)
    if circuit_result is None:
        return 0.0, None
    
    circuit_bitsets, _ = circuit_result
    full_match_percentage = calculate_match_percentage_bitwise(circuit_bitsets, target_bitsets, target_inputs)
    
    # Convert to dictionary format
    full_truth_table = {}
    for input_combo_int in range(max_combinations):
        input_values = []
        for i in range(target_inputs):
            input_values.append((input_combo_int >> i) & 1)
        input_tuple = tuple(input_values)
        
        output_values = []
        for output_pin in range(target_outputs):
            output_val = (circuit_bitsets[output_pin] >> input_combo_int) & 1
            output_values.append(output_val)
        
        full_truth_table[input_tuple] = tuple(output_values)
    
    return full_match_percentage, full_truth_table


def evaluate_circuit_progressive_fallback(circuit, target_truth_table: Dict[Tuple[int, ...], Tuple[int, ...]], tech_pool, num_samples: int = LAZY_EVAL_SAMPLES) -> Tuple[float, Optional[Dict[Tuple[int, ...], Tuple[int, ...]]]]:
    """Progressively evaluate circuit against target function with early termination (fallback version)"""
    import random
    from circuit import evaluate_circuit, generate_circuit_truth_table, calculate_match_percentage
    
    target_inputs_list: List[Tuple[int, ...]] = list(target_truth_table.keys())
    
    # If we have fewer samples than requested, use all
    actual_samples: int = min(num_samples, len(target_inputs_list))
    
    # Randomly sample input combinations
    sampled_inputs: List[Tuple[int, ...]] = random.sample(target_inputs_list, actual_samples)
    
    matches: int = 0
    evaluated_pairs: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
    
    for input_combo in sampled_inputs:
        try:
            # Evaluate circuit for this input combination
            outputs: List[int] = evaluate_circuit(circuit, input_combo, tech_pool)
            circuit_outputs: Tuple[int, ...] = tuple(outputs)
            evaluated_pairs[input_combo] = circuit_outputs
            
            # Check if it matches target
            expected_outputs: Tuple[int, ...] = target_truth_table[input_combo]
            if circuit_outputs == expected_outputs:
                matches += 1
                
        except Exception:
            # If evaluation fails, circuit is invalid
            return 0.0, None
    
    # Calculate match percentage from sample
    sample_match_percentage: float = matches / actual_samples if actual_samples > 0 else 0.0
    
    # Return early if below threshold
    if sample_match_percentage < MATCH_THRESHOLD:
        return sample_match_percentage, None
    
    # If sample looks promising, generate full truth table
    full_truth_table: Optional[Dict[Tuple[int, ...], Tuple[int, ...]]] = generate_circuit_truth_table(circuit, tech_pool)
    if full_truth_table is None:
        return 0.0, None
    
    # Calculate actual match percentage
    full_match_percentage: float = calculate_match_percentage(full_truth_table, target_truth_table)
    
    return full_match_percentage, full_truth_table