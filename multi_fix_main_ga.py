import random
import time
import itertools
import csv
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from config import *
from datetime import datetime
from target_functions import TARGET_FUNCTIONS, get_io_distribution
from typing import Dict, List, Tuple, Optional, Set, Any, Union

# Global caches for preprocessed data
BITSET_CACHE = {
    'target_functions': {},  # func_name -> {'inputs': int, 'outputs': int, 'bitsets': List[int]}
    'primitives': {},        # primitive_id -> {'inputs': int, 'outputs': int, 'bitsets': List[int]}
    'io_mapping': {},        # (inputs, outputs) -> [func_name1, func_name2, ...]
    'max_inputs': 0
}

# Cost cache with invalidation
COST_CACHE = {}  # tech_id -> cost

# Batched logging system
LOG_BATCH = []  # List of (tech_filename, func_name, circuit, generation, match_percentage)


def bit_inputs(n: int):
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

def invalidate_cost_cache(tech_id: Optional[int] = None) -> None:
    """Invalidate cost cache for specific tech_id or all if None"""
    global COST_CACHE
    if tech_id is None:
        COST_CACHE.clear()
    else:
        COST_CACHE.pop(tech_id, None)

class Circuit:
    def __init__(self, genome: List[int], num_inputs: int, num_outputs: int, tech_id: Optional[int] = None):
        self.genome: List[int] = genome  # CGP representation
        self.num_inputs: int = num_inputs
        self.num_outputs: int = num_outputs
        self.tech_id: Optional[int] = tech_id
        self.truth_table: Optional[Dict[Tuple[int, ...], Tuple[int, ...]]] = None
        self.bitset_truth_table: Optional[List[int]] = None  # Bitset representation for performance
        self.cost: Optional[int] = None
        self._parsed_genome: Optional[Dict[str, Any]] = None  # Cache for parsed genome
    
    def get_truth_table_dict(self) -> Optional[Dict[Tuple[int, ...], Tuple[int, ...]]]:
        """Convert bitset truth table to dict format lazily (only when needed)"""
        if self.truth_table is not None:
            return self.truth_table
        
        if self.bitset_truth_table is not None:
            # Convert bitset to dict format
            truth_table_dict = {}
            for pos in range(2 ** self.num_inputs):
                input_bits = tuple((pos >> i) & 1 for i in range(self.num_inputs))
                output_bits = tuple((col >> pos) & 1 for col in self.bitset_truth_table)
                truth_table_dict[input_bits] = output_bits
            self.truth_table = truth_table_dict
            return truth_table_dict
        
        return None
    
    def __repr__(self) -> str:
        return f"Circuit(id={self.tech_id}, inputs={self.num_inputs}, outputs={self.num_outputs}, cost={self.cost})"

class TechnologyPool:
    def __init__(self):
        self.technologies: Dict[int, Circuit] = {}  # tech_id -> Circuit
        self.archived: Dict[int, Circuit] = {}  # tech_id -> Circuit
        self.next_id: int = 1
        self.function_map: Dict[Tuple[int, int], Dict[str, int]] = {}  # (inputs, outputs) -> {func_name: tech_id}
        self.best_matches: Dict[str, Tuple[float, Optional[int]]] = {}  # func_name -> (match_percentage, tech_id)
        self.function_history: Dict[str, List[Tuple[int, int, int, float]]] = {}  # func_name -> [(tech_id, cost, generation, match_percentage)]
        
        # Note: NAND is handled as a primitive, not as a technology
        # Don't add NAND to tech pool to avoid duplication and self-reference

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

def evaluate_primitive_bitwise(primitive_id: int, inputs: List[int]) -> List[int]:
    """Evaluate a primitive function using bitwise operations"""
    if primitive_id not in BITSET_CACHE['primitives']:
        # Fallback to original method if not cached
        return evaluate_primitive(primitive_id, inputs)
    
    cached_data = BITSET_CACHE['primitives'][primitive_id]
    
    # Convert input values to bit position
    bit_pos = 0
    for i, val in enumerate(inputs):
        bit_pos |= val << i
    
    # Extract output values from bitsets
    outputs = []
    for bitset in cached_data['bitsets']:
        output_val = (bitset >> bit_pos) & 1
        outputs.append(output_val)
    
    return outputs

def generate_circuit_truth_table_bitwise(circuit: Circuit, tech_pool: TechnologyPool) -> Optional[Tuple[List[int], int]]:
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

def get_num_outputs_for_tech(tech_id: int, tech_pool: TechnologyPool) -> int:
    """Get the number of outputs for a technology or primitive"""
    if tech_id in PRIMITIVES:
        return PRIMITIVES[tech_id]['outputs']
    elif tech_id in tech_pool.technologies:
        return tech_pool.technologies[tech_id].num_outputs
    elif tech_id in tech_pool.archived:
        return tech_pool.archived[tech_id].num_outputs
    else:
        raise ValueError(f"Unknown technology: {tech_id}")

def get_num_inputs_for_tech(tech_id: int, tech_pool: TechnologyPool) -> int:
    """Get the number of inputs for a technology or primitive"""
    if tech_id in PRIMITIVES:
        return PRIMITIVES[tech_id]['inputs']
    elif tech_id in tech_pool.technologies:
        return tech_pool.technologies[tech_id].num_inputs
    elif tech_id in tech_pool.archived:
        return tech_pool.archived[tech_id].num_inputs
    else:
        raise ValueError(f"Unknown technology: {tech_id}")

def parse_genome(circuit: Circuit, tech_pool: TechnologyPool) -> Dict[str, Any]:
    """Parse genome into structured components and connections, with caching"""
    if circuit._parsed_genome is not None:
        return circuit._parsed_genome
    
    genome: List[int] = circuit.genome
    num_outputs: int = circuit.num_outputs
    
    # Parse components
    components: List[Tuple[int, List[Tuple[int, int]]]] = []
    tech_ids_used: Set[int] = set()
    genome_pos: int = 0
    
    while genome_pos < len(genome):
        # Check if we've reached output section
        remaining_length = len(genome) - genome_pos
        if remaining_length == num_outputs * 2:
            break  # Rest is output connections
            
        func_type = genome[genome_pos]
        genome_pos += 1
        tech_ids_used.add(func_type)
        
        # Get number of inputs for this component
        num_comp_inputs = get_num_inputs_for_tech(func_type, tech_pool)
        
        # Parse input connections
        input_connections: List[Tuple[int, int]] = []
        for _ in range(num_comp_inputs):
            input_node: int = genome[genome_pos]
            input_pin: int = genome[genome_pos + 1]
            input_connections.append((input_node, input_pin))
            genome_pos += 2
            
        components.append((func_type, input_connections))
    
    # Parse output connections
    output_connections: List[Tuple[int, int]] = []
    for _ in range(num_outputs):
        output_node: int = genome[genome_pos]
        output_pin: int = genome[genome_pos + 1]
        output_connections.append((output_node, output_pin))
        genome_pos += 2
    
    # Cache the parsed result
    parsed_data: Dict[str, Any] = {
        'components': components,
        'output_connections': output_connections,
        'tech_ids_used': tech_ids_used
    }
    circuit._parsed_genome = parsed_data
    return parsed_data

def generate_truth_table(inputs: int) -> List[Tuple[int, ...]]:
    """Generate all possible input combinations for n inputs"""
    return list(itertools.product([0, 1], repeat=inputs))

def evaluate_primitive(primitive_id: int, inputs: List[int]) -> List[int]:
    """Evaluate a primitive function with given inputs"""
    truth_table = PRIMITIVES[primitive_id]['truth_table']
    input_tuple: Tuple[int, ...] = tuple(inputs)
    if input_tuple in truth_table:
        return list(truth_table[input_tuple])
    raise ValueError(f"Invalid inputs {inputs} for primitive {primitive_id}")

def evaluate_technology(tech_id: int, inputs: List[int], tech_pool: TechnologyPool) -> List[int]:
    """Evaluate a technology with given inputs"""
    if tech_id in tech_pool.technologies:
        circuit: Circuit = tech_pool.technologies[tech_id]
    elif tech_id in tech_pool.archived:
        circuit = tech_pool.archived[tech_id]
    else:
        raise ValueError(f"Technology {tech_id} not found in active or archived pool")
    
    # For primitives, evaluate directly
    if tech_id == 0:
        return evaluate_primitive(0, inputs)
    
    # For complex circuits, use stored truth table
    input_tuple: Tuple[int, ...] = tuple(inputs)
    truth_table_dict = circuit.get_truth_table_dict()
    if truth_table_dict and input_tuple in truth_table_dict:
        return list(truth_table_dict[input_tuple])
    raise ValueError(f"Invalid inputs {inputs} for technology {tech_id}")

def evaluate_circuit(circuit: Circuit, input_values: Tuple[int, ...], tech_pool: TechnologyPool) -> List[int]:
    """Evaluate a circuit with given input values, only evaluating nodes required for outputs"""
    num_inputs: int = circuit.num_inputs
    
    # Get parsed genome data
    parsed_data: Dict[str, Any] = parse_genome(circuit, tech_pool)
    components: List[Tuple[int, List[Tuple[int, int]]]] = parsed_data['components']
    output_connections: List[Tuple[int, int]] = parsed_data['output_connections']
    
    # Store outputs as lists to support multi-output components
    node_values: Dict[int, List[int]] = {}
    
    # Set input values (inputs are single-output)
    for i in range(num_inputs):
        node_values[i] = [input_values[i]]
    
    # Find all nodes that are actually needed for the outputs
    required_nodes: Set[int] = set()
    
    def find_required_nodes(node_id: int) -> None:
        """Recursively find all nodes required to compute the given node"""
        if node_id in required_nodes or node_id < num_inputs:
            return  # Already processed or is an input
        
        required_nodes.add(node_id)
        
        # Find the component that produces this node
        comp_idx = node_id - num_inputs
        if 0 <= comp_idx < len(components):
            _, input_connections = components[comp_idx]
            # Recursively mark all input nodes as required
            for input_node, _ in input_connections:
                find_required_nodes(input_node)
    
    # Start from output connections and work backwards
    for output_node, _ in output_connections:
        find_required_nodes(output_node)
    
    # Evaluate only the required components in topological order
    for comp_idx, (func_type, input_connections) in enumerate(components):
        node_id: int = num_inputs + comp_idx
        
        # Skip evaluation if this node is not required
        if node_id not in required_nodes:
            continue
        
        # Get input values from specified pins
        input_vals: List[int] = []
        for input_node, input_pin in input_connections:
            input_vals.append(node_values[input_node][input_pin])
        
        # Evaluate component
        if func_type in PRIMITIVES:
            result: List[int] = evaluate_primitive(func_type, input_vals)
        else:
            result = evaluate_technology(func_type, input_vals, tech_pool)
        
        # Store all outputs
        node_values[node_id] = result
    
    # Get circuit outputs from specified pins
    output_values: List[int] = []
    for output_node, output_pin in output_connections:
        output_values.append(node_values[output_node][output_pin])
    
    return output_values

def generate_circuit_truth_table(circuit: Circuit, tech_pool: TechnologyPool) -> Optional[Dict[Tuple[int, ...], Tuple[int, ...]]]:
    """Generate complete truth table for a circuit"""
    truth_table: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
    input_combinations: List[Tuple[int, ...]] = generate_truth_table(circuit.num_inputs)
    
    for input_combo in input_combinations:
        try:
            outputs: List[int] = evaluate_circuit(circuit, input_combo, tech_pool)
            truth_table[input_combo] = tuple(outputs)
        except Exception:
            # If evaluation fails, this is an invalid circuit
            return None
    
    return truth_table

def calculate_circuit_cost(circuit: Circuit, tech_pool: TechnologyPool) -> Union[int, float]:
    """Calculate total primitive cost of a circuit recursively with caching"""
    # Check cache first
    if circuit.tech_id is not None and circuit.tech_id in COST_CACHE:
        return COST_CACHE[circuit.tech_id]
    
    if circuit.tech_id == 0:  # NAND primitive
        cost = 1
        if circuit.tech_id is not None:
            COST_CACHE[circuit.tech_id] = cost
        return cost
    
    total_cost: int = 0
    
    # Get parsed genome data
    parsed_data: Dict[str, Any] = parse_genome(circuit, tech_pool)
    components: List[Tuple[int, List[Tuple[int, int]]]] = parsed_data['components']
    
    # Calculate cost for each component
    for func_type, _ in components:
        if func_type in PRIMITIVES:
            total_cost += PRIMITIVES[func_type]['cost']
        else:
            # Recursive cost calculation
            if func_type in tech_pool.technologies:
                sub_circuit: Circuit = tech_pool.technologies[func_type]
                cost_result = calculate_circuit_cost(sub_circuit, tech_pool)
                if isinstance(cost_result, float) and cost_result == float('inf'):
                    return float('inf')
                total_cost += cost_result
            elif func_type in tech_pool.archived:
                sub_circuit = tech_pool.archived[func_type]
                cost_result = calculate_circuit_cost(sub_circuit, tech_pool)
                if isinstance(cost_result, float) and cost_result == float('inf'):
                    return float('inf')
                total_cost += cost_result
            else:
                # Technology not found in active or archived pool
                return float('inf')
    
    # Cache the result
    if circuit.tech_id is not None:
        COST_CACHE[circuit.tech_id] = total_cost
    
    return total_cost

def mutate_circuit(circuit: Circuit, tech_pool: TechnologyPool, num_mutations: int = MUTATION_CONNECTIONS) -> Circuit:
    """Mutate a circuit by changing random connections according to CGP rules"""
    # Create a copy of the genome
    mutated_genome: List[int] = circuit.genome.copy()
    num_components: int = 0
    
    # Parse genome to understand structure
    genome_pos = 0
    component_positions = []  # Store positions of components and their inputs
    
    # Parse components
    while genome_pos < len(mutated_genome):
        # Check if we've reached output section
        remaining_length = len(mutated_genome) - genome_pos
        if remaining_length == circuit.num_outputs * 2:
            break  # Rest is output connections
            
        func_type = mutated_genome[genome_pos]
        component_start = genome_pos
        genome_pos += 1
        
        # Get number of inputs for this component
        num_comp_inputs = get_num_inputs_for_tech(func_type, tech_pool)
        
        # Store input connection positions
        input_positions = []
        for i in range(num_comp_inputs):
            input_positions.append((genome_pos, genome_pos + 1))  # (node_pos, pin_pos)
            genome_pos += 2
            
        component_positions.append({
            'func_pos': component_start,
            'input_positions': input_positions,
            'component_index': num_components
        })
        num_components += 1
    
    # Store output connection positions
    output_positions = []
    for i in range(circuit.num_outputs):
        output_positions.append((genome_pos, genome_pos + 1))  # (node_pos, pin_pos)
        genome_pos += 2
    
    # Prepare node output counts for valid connection checking
    node_output_counts = {}
    for i in range(circuit.num_inputs):
        node_output_counts[i] = 1  # Inputs have 1 output
    
    # Count outputs for each component
    for comp_data in component_positions:
        func_type = mutated_genome[comp_data['func_pos']]
        comp_outputs = get_num_outputs_for_tech(func_type, tech_pool)
        node_id = circuit.num_inputs + comp_data['component_index']
        node_output_counts[node_id] = comp_outputs
    
    # Collect all mutable positions (component inputs and circuit outputs)
    mutable_positions = []
    
    # Add component input positions
    for comp_data in component_positions:
        for node_pos, pin_pos in comp_data['input_positions']:
            max_input_index = circuit.num_inputs + comp_data['component_index'] - 1
            if max_input_index < 0:
                max_input_index = circuit.num_inputs - 1
            mutable_positions.append({
                'node_pos': node_pos,
                'pin_pos': pin_pos,
                'max_node': max_input_index,
                'type': 'component_input'
            })
    
    # Add output positions
    for node_pos, pin_pos in output_positions:
        if num_components > 0:
            max_node = circuit.num_inputs + num_components - 1
            min_node = circuit.num_inputs
        else:
            max_node = circuit.num_inputs - 1
            min_node = 0
        mutable_positions.append({
            'node_pos': node_pos,
            'pin_pos': pin_pos,
            'max_node': max_node,
            'min_node': min_node,
            'type': 'circuit_output'
        })
    
    # Perform mutations
    if len(mutable_positions) > 0:
        # Select random positions to mutate
        positions_to_mutate = random.sample(mutable_positions, 
                                          min(num_mutations, len(mutable_positions)))
        
        for pos_data in positions_to_mutate:
            if pos_data['type'] == 'component_input':
                # Mutate component input
                new_node = random.randint(0, pos_data['max_node'])
                new_pin = random.randint(0, node_output_counts[new_node] - 1)
            else:  # circuit_output
                # Mutate circuit output
                new_node = random.randint(pos_data['min_node'], pos_data['max_node'])
                new_pin = random.randint(0, node_output_counts[new_node] - 1)
            
            mutated_genome[pos_data['node_pos']] = new_node
            mutated_genome[pos_data['pin_pos']] = new_pin
    
    # Create new circuit with mutated genome
    return Circuit(mutated_genome, circuit.num_inputs, circuit.num_outputs)

def generate_random_circuit(tech_pool: TechnologyPool, io_distribution: Dict[Tuple[int, int], float]) -> Circuit:
    """Generate a random circuit using CGP methodology"""
    # Select input/output configuration based on target function distribution
    io_options: List[Tuple[int, int]] = list(io_distribution.keys())
    io_weights: List[float] = list(io_distribution.values())
    
    # Weighted random selection
    total_weight = sum(io_weights)
    rand_val = random.random() * total_weight
    cum_weight = 0
    selected_io = io_options[0]
    
    for io_config, weight in zip(io_options, io_weights):
        cum_weight += weight
        if rand_val <= cum_weight:
            selected_io = io_config
            break
    
    num_inputs, num_outputs = selected_io
    
    # Select number of components
    num_components = random.randint(COMPONENT_RANGE_MIN, COMPONENT_RANGE_MAX)
    
    # Available technologies (primitives + tech pool)
    # Remove tech pool keys that are already in primitives to avoid duplication
    primitive_keys = set(PRIMITIVES.keys())
    tech_keys = [k for k in tech_pool.technologies.keys() if k not in primitive_keys]
    available_techs = list(PRIMITIVES.keys()) + tech_keys
    
    # Generate genome
    genome = []
    
    # Track output counts for each node
    node_output_counts = {}
    for i in range(num_inputs):
        node_output_counts[i] = 1  # Inputs have 1 output
    
    # Generate components
    for comp_idx in range(num_components):
        # Select function type
        func_type = random.choice(available_techs)
        genome.append(func_type)
        
        # Get number of inputs and outputs for this component
        comp_inputs = get_num_inputs_for_tech(func_type, tech_pool)
        comp_outputs = get_num_outputs_for_tech(func_type, tech_pool)
        node_id = num_inputs + comp_idx
        node_output_counts[node_id] = comp_outputs
        
        # Select inputs (can connect to circuit inputs or previous components)
        max_input_index = num_inputs + comp_idx - 1
        if max_input_index < 0:
            max_input_index = num_inputs - 1
        
        # Generate all required input connections
        for _ in range(comp_inputs):
            input_node = random.randint(0, max_input_index)
            input_pin = random.randint(0, node_output_counts[input_node] - 1)
            genome.extend([input_node, input_pin])
    
    # Generate output connections
    for _ in range(num_outputs):
        # Outputs can connect to any component (not inputs)
        if num_components > 0:
            output_node = random.randint(num_inputs, num_inputs + num_components - 1)
            output_pin = random.randint(0, node_output_counts[output_node] - 1)
        else:
            # Fallback to inputs
            output_node = random.randint(0, num_inputs - 1)
            output_pin = 0
        genome.extend([output_node, output_pin])
    
    return Circuit(genome, num_inputs, num_outputs)

def calculate_match_percentage(circuit_truth_table: Dict[Tuple[int, ...], Tuple[int, ...]], target_truth_table: Dict[Tuple[int, ...], Tuple[int, ...]]) -> float:
    """Calculate percentage match between circuit and target truth tables"""
    if len(circuit_truth_table) != len(target_truth_table):
        return 0.0
    
    matches: int = 0
    total: int = len(target_truth_table)
    
    # Both truth tables are now dictionaries, so we can directly compare
    for target_inputs, target_outputs in target_truth_table.items():
        if target_inputs in circuit_truth_table:
            if circuit_truth_table[target_inputs] == target_outputs:
                matches += 1
    
    return matches / total if total > 0 else 0.0

def evaluate_circuit_bitset(circuit: Circuit, tech_pool: TechnologyPool) -> Tuple[List[int], int]:
    n, m = circuit.num_inputs, circuit.num_outputs
    in_cols, FULL, L = bit_inputs(n)

    parsed = parse_genome(circuit, tech_pool)
    comps = parsed['components']
    outs = parsed['output_connections']

    node_cols = [[in_cols[i]] for i in range(n)]  # inputs: 1 output each
    lut_cache = {}  # tech_id -> (k,m,lut)

    for comp_idx, (func_id, inputs) in enumerate(comps):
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

def evaluate_circuit_progressive_bitwise(circuit: Circuit, func_name: str, tech_pool: TechnologyPool, num_samples: int = LAZY_EVAL_SAMPLES, bitset_cache: Optional[Dict] = None) -> Tuple[float, Optional[Dict[Tuple[int, ...], Tuple[int, ...]]]]:
    """Progressively evaluate circuit against target function using bitwise operations with early termination"""
    cache = bitset_cache if bitset_cache is not None else BITSET_CACHE
    
    if func_name not in cache['target_functions']:
        # Fallback to original method if not cached
        target_func = TARGET_FUNCTIONS[func_name]
        return evaluate_circuit_progressive(circuit, target_func['truth_table'], tech_pool, num_samples)
    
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

def evaluate_circuit_progressive(circuit: Circuit, target_truth_table: Dict[Tuple[int, ...], Tuple[int, ...]], tech_pool: TechnologyPool, num_samples: int = LAZY_EVAL_SAMPLES) -> Tuple[float, Optional[Dict[Tuple[int, ...], Tuple[int, ...]]]]:
    """Progressively evaluate circuit against target function with early termination"""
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

def update_technology_costs(tech_pool: TechnologyPool, updated_tech_id: int) -> None:
    """Update costs of all technologies that might use the updated technology"""
    # Invalidate cost cache for all technologies since dependencies may have changed
    invalidate_cost_cache()
    for tech_id, circuit in tech_pool.technologies.items():
        if tech_id != updated_tech_id:
            circuit.cost = calculate_circuit_cost(circuit, tech_pool)

def can_replace_technology(old_tech_id: int, new_tech_id: int, tech_pool: TechnologyPool) -> bool:
    """Check if old technology can be replaced by new technology in all dependent circuits"""
    old_circuit: Circuit = tech_pool.technologies[old_tech_id]
    new_circuit: Circuit = tech_pool.technologies[new_tech_id]
    
    # Must have same number of outputs to be replaceable
    if old_circuit.num_outputs != new_circuit.num_outputs:
        return False
    
    # Find all circuits that use old_tech_id
    dependent_circuits = []
    for tech_id, circuit in tech_pool.technologies.items():
        if tech_id != old_tech_id:
            # Check if old_tech_id appears in genome using cached parsing
            parsed_data = parse_genome(circuit, tech_pool)
            if old_tech_id in parsed_data['tech_ids_used']:
                dependent_circuits.append(tech_id)
    
    # Check if replacement would maintain or improve match percentages
    for dep_tech_id in dependent_circuits:
        dep_circuit = tech_pool.technologies[dep_tech_id]
        
        # Create modified circuit with new technology
        modified_genome = dep_circuit.genome.copy()
        genome_pos = 0
        
        while genome_pos < len(modified_genome):
            # Check if we've reached output section
            remaining_length = len(modified_genome) - genome_pos
            if remaining_length == dep_circuit.num_outputs * 2:
                break  # Rest is output connections
                
            if modified_genome[genome_pos] == old_tech_id:
                modified_genome[genome_pos] = new_tech_id
                
            func_type = modified_genome[genome_pos]
            genome_pos += 1
            # Skip input connections
            num_comp_inputs = get_num_inputs_for_tech(func_type, tech_pool)
            genome_pos += num_comp_inputs * 2
        
        modified_circuit = Circuit(modified_genome, dep_circuit.num_inputs, dep_circuit.num_outputs)
        
        # Generate truth table for modified circuit
        modified_truth_table = generate_circuit_truth_table(modified_circuit, tech_pool)
        if modified_truth_table is None:
            return False  # Invalid circuit
        
        # Calculate costs
        old_cost = calculate_circuit_cost(dep_circuit, tech_pool)
        modified_circuit.truth_table = modified_truth_table
        new_cost = calculate_circuit_cost(modified_circuit, tech_pool)
        
        # Check if this maintains match percentage and reduces cost
        current_match = None
        new_match = None
        
        # Find what target functions this circuit matches
        for func_name, func_data in TARGET_FUNCTIONS.items():
            if (func_data['inputs'], func_data['outputs']) == (dep_circuit.num_inputs, dep_circuit.num_outputs):
                current_truth_table = dep_circuit.get_truth_table_dict()
                if current_truth_table:
                    current_match = calculate_match_percentage(current_truth_table, func_data['truth_table'])
                    new_match = calculate_match_percentage(modified_truth_table, func_data['truth_table'])
                
                if new_match < current_match or (new_match == current_match and new_cost >= old_cost):
                    return False
    
    return True

def replace_technology_in_pool(old_tech_id, new_tech_id, tech_pool):
    """Replace old technology with new technology in dependent circuits"""
    affected_circuits = []
    
    for tech_id, circuit in list(tech_pool.technologies.items()):
        if tech_id != old_tech_id:
            # Check if old_tech_id is used in this circuit using cached parsing
            parsed_data = parse_genome(circuit, tech_pool)
            if old_tech_id in parsed_data['tech_ids_used']:
                # Replace old_tech_id with new_tech_id in genome
                genome = circuit.genome
                genome_pos = 0
                
                while genome_pos < len(genome):
                    # Check if we've reached output section
                    remaining_length = len(genome) - genome_pos
                    if remaining_length == circuit.num_outputs * 2:
                        break  # Rest is output connections
                        
                    if genome[genome_pos] == old_tech_id:
                        genome[genome_pos] = new_tech_id
                        
                    func_type = genome[genome_pos]
                    genome_pos += 1
                    # Skip input connections
                    num_comp_inputs = get_num_inputs_for_tech(func_type, tech_pool)
                    genome_pos += num_comp_inputs * 2
                
                # Clear cached parsed genome since genome changed
                circuit._parsed_genome = None
                # Regenerate truth table and cost
                circuit.truth_table = generate_circuit_truth_table(circuit, tech_pool)
                circuit.cost = calculate_circuit_cost(circuit, tech_pool)
                affected_circuits.append(tech_id)
    
    return affected_circuits

def is_technology_used(tech_id, tech_pool):
    """Check if a technology is used by any other technology in the pool"""
    for other_tech_id, circuit in tech_pool.technologies.items():
        if other_tech_id != tech_id:
            # Check if tech_id is used using cached parsing
            parsed_data = parse_genome(circuit, tech_pool)
            if tech_id in parsed_data['tech_ids_used']:
                return True
    return False

def initialize_logs() -> Tuple[str, str]:
    """Initialize log files for tracking evolution progress"""
    timestamp: str = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename: str = f"evolution_log_{timestamp}.csv"
    tech_filename: str = f"target_functions_log_{timestamp}.txt"
    
    # Create CSV header with all target functions
    csv_header = ['generation', 'tech_pool_size', 'archived_pool_size']
    csv_header.extend(sorted(TARGET_FUNCTIONS.keys()))
    
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
    
    return csv_filename, tech_filename

def write_tech_log_header(tech_filename: str) -> None:
    """Write gate encoding scheme at the top of tech log file"""
    with open(tech_filename, 'w') as f:
        f.write("GATE INTEGER ENCODING SCHEME\n")
        f.write("===========================\n\n")
        f.write("Primitive Gates:\n")
        for gate_id, gate_info in PRIMITIVES.items():
            f.write(f"  {gate_id}: {gate_info['name']} ({gate_info['inputs']} inputs, {gate_info['outputs']} outputs)\n")
        f.write("\nTechnology IDs:\n")
        f.write("  Tech IDs start from 1 and increment for each new technology added to the pool\n")
        f.write("\n" + "="*60 + "\n\n")

def log_generation_data(csv_filename: str, generation: int, tech_pool: TechnologyPool) -> None:
    """Log current generation data to CSV file"""
    row_data = [generation, len(tech_pool.technologies), len(tech_pool.archived)]
    
    # For each target function, find the best matching tech and its cost
    for func_name in sorted(TARGET_FUNCTIONS.keys()):
        cost = ''
        if func_name in tech_pool.best_matches:
            _, tech_id = tech_pool.best_matches[func_name]
            if tech_id and tech_id in tech_pool.technologies:
                cost = tech_pool.technologies[tech_id].cost
        row_data.append(cost)
    
    with open(csv_filename, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row_data)

def append_technology_to_log_batch(tech_filename, func_name, circuit, generation, match_percentage):
    """Add a new technology to the log batch for later writing"""
    global LOG_BATCH
    LOG_BATCH.append((tech_filename, func_name, circuit, generation, match_percentage))

def flush_log_batch():
    """Write all batched log entries to files"""
    global LOG_BATCH
    if not LOG_BATCH:
        return
    
    # Group by filename for efficient writing
    file_entries = {}
    for tech_filename, func_name, circuit, generation, match_percentage in LOG_BATCH:
        if tech_filename not in file_entries:
            file_entries[tech_filename] = []
        
        # Convert truth_table to dict only when logging
        truth_table_dict = circuit.get_truth_table_dict()
        
        file_entries[tech_filename].append((func_name, circuit, generation, match_percentage, truth_table_dict))
    
    # Write to each file
    for tech_filename, entries in file_entries.items():
        with open(tech_filename, 'a') as f:
            for func_name, circuit, generation, match_percentage, truth_table_dict in entries:
                f.write(f"NEW TECHNOLOGY: {func_name} (Gen {generation})\n")
                f.write(f"  Tech ID: {circuit.tech_id}\n")
                f.write(f"  Cost: {circuit.cost}\n")
                f.write(f"  Match: {match_percentage * 100:.1f}%\n")
                f.write(f"  Inputs: {circuit.num_inputs}, Outputs: {circuit.num_outputs}\n")
                f.write(f"  Genome: {circuit.genome}\n")
                if truth_table_dict:
                    f.write(f"  Truth Table: {truth_table_dict}\n")
                f.write("\n")
    
    # Clear the batch
    LOG_BATCH.clear()

def append_technology_to_log(tech_filename, func_name, circuit, generation, match_percentage, print_new_tech=False):
    """Add a new technology to log - print immediately, batch file writing"""
    # Print immediately for real-time feedback (can be disabled for mutations which have their own printing)
    if print_new_tech and match_percentage >= MATCH_THRESHOLD:
        print(f"📈 NEW TECH: {func_name} {match_percentage*100:.1f}% match (Tech #{circuit.tech_id}, Cost: {circuit.cost})")
    
    # Batch the file writing
    append_technology_to_log_batch(tech_filename, func_name, circuit, generation, match_percentage)

def log_final_target_functions(tech_filename, tech_pool):
    """Log complete history of all target function technologies"""
    with open(tech_filename, 'a') as f:
        f.write("\n" + "="*60 + "\n")
        f.write("COMPLETE TECHNOLOGY HISTORY BY TARGET FUNCTION\n")
        f.write("="*60 + "\n\n")
        
        for func_name in sorted(TARGET_FUNCTIONS.keys()):
            f.write(f"Function: {func_name}\n")
            f.write("-" * 40 + "\n")
            
            if func_name in tech_pool.function_history:
                history = tech_pool.function_history[func_name]
                f.write(f"Total technologies developed: {len(history)}\n\n")
                
                for tech_id, cost, gen, match_pct in history:
                    f.write(f"  Tech ID: {tech_id} (Gen {gen})\n")
                    f.write(f"    Cost: {cost}\n")
                    f.write(f"    Match: {match_pct * 100:.1f}%\n")
                    
                    # Get the circuit if it's still available
                    if tech_id in tech_pool.technologies:
                        circuit = tech_pool.technologies[tech_id]
                        f.write(f"    Status: Active\n")
                        f.write(f"    Genome: {circuit.genome}\n")
                    elif tech_id in tech_pool.archived:
                        circuit = tech_pool.archived[tech_id]
                        f.write(f"    Status: Archived\n")
                        f.write(f"    Genome: {circuit.genome}\n")
                    else:
                        f.write(f"    Status: Replaced\n")
                    f.write("\n")
                
                # Show current best
                if func_name in tech_pool.best_matches:
                    match_percentage, best_tech_id = tech_pool.best_matches[func_name]
                    f.write(f"  Current best: Tech ID {best_tech_id} (Cost: ")
                    if best_tech_id in tech_pool.technologies:
                        f.write(f"{tech_pool.technologies[best_tech_id].cost}")
                    f.write(f", Match: {match_percentage * 100:.1f}%)\n")
            else:
                f.write("  No technologies developed\n")
            f.write("\n")

def generate_candidate_circuit_worker(args):
    """Worker function for multiprocessing that takes serialized arguments"""
    tech_pool, io_distribution, bitset_cache = args
    return generate_candidate_circuit(tech_pool, io_distribution, bitset_cache)

def generate_candidate_circuit(tech_pool: TechnologyPool, io_distribution: Dict[Tuple[int, int], float], bitset_cache: Dict):
    circuit = generate_random_circuit(tech_pool, io_distribution)
    
    # Use progressive evaluation to find best match
    best_match_func = None
    best_match_percentage = 0.0
    best_truth_table = None
    
    # Use IO mapping for efficient lookup
    io_key = (circuit.num_inputs, circuit.num_outputs)
    compatible_functions = bitset_cache['io_mapping'].get(io_key, [])
    
    # Test against compatible target functions with bitwise lazy evaluation
    for func_name in compatible_functions:
        match_percentage, truth_table = evaluate_circuit_progressive_bitwise(
            circuit, func_name, tech_pool, LAZY_EVAL_SAMPLES, bitset_cache
        )
        
        if match_percentage > best_match_percentage:
            best_match_percentage = match_percentage
            best_match_func = func_name
            best_truth_table = truth_table

    if best_match_func and best_match_percentage >= MATCH_THRESHOLD and best_truth_table is not None:
        circuit.truth_table = best_truth_table  # Keep for compatibility
        circuit.cost = calculate_circuit_cost(circuit, tech_pool)
        circuit.best_match_func = best_match_func
        circuit.best_match_percentage = best_match_percentage
        return circuit, best_match_func, best_match_percentage, best_truth_table

    return None, None, 0.0, None

def main(num_generations: int = GENERATIONS) -> None:
    print("Starting Digital Circuit Evolution with Genetic Algorithm (Multi-Output Fix + GA + Bitwise)")
    print(f"Target functions: {len(TARGET_FUNCTIONS)}")
    print(f"Generations: {num_generations}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Mutation enabled: {ENABLE_MUTATION}")
    if ENABLE_MUTATION:
        print(f"Mutation connections: {MUTATION_CONNECTIONS}")
    print(f"Log interval: {LOG_INTERVAL}")
    print("-" * 50)
    
    # Preprocess truth tables to bitsets for fast evaluation
    print("Preprocessing truth tables to bitsets...")
    preprocess_truth_tables_to_bitsets()
    print(f"Preprocessed {len(BITSET_CACHE['target_functions'])} target functions and {len(BITSET_CACHE['primitives'])} primitives")
    print("-" * 50)
    
    # Initialize
    tech_pool: TechnologyPool = TechnologyPool()
    io_distribution: Dict[Tuple[int, int], float] = get_io_distribution()
    start_time: float = time.time()
    
    # Initialize logging
    csv_filename: str
    tech_filename: str
    csv_filename, tech_filename = initialize_logs()
    write_tech_log_header(tech_filename)
    print(f"Logging to: {csv_filename} and {tech_filename}")
    
    matched_functions: Set[str] = set()
    
    with ProcessPoolExecutor(max_workers=16) as pool:
        for generation in range(num_generations):
            # Create argument tuples for each worker process
            args_list = [(tech_pool, io_distribution, BITSET_CACHE) for _ in range(BATCH_SIZE)]
            results = [pool.submit(generate_candidate_circuit_worker, args) for args in args_list]

            for future in as_completed(results):
                circuit, best_match_func, best_match_percentage, _ = future.result()
                if circuit is None:
                    continue

                if not best_match_func or best_match_percentage < MATCH_THRESHOLD:
                    continue
                    
                current_best = tech_pool.best_matches.get(best_match_func, (0.0, None))
                current_percentage, current_tech_id = current_best
                
                should_add = False
                should_replace = False
                
                if best_match_percentage > current_percentage:
                    should_add = True
                    should_replace = current_tech_id is not None
                elif best_match_percentage == current_percentage and current_tech_id is not None:
                    current_circuit = tech_pool.technologies[current_tech_id]
                    if circuit.cost < current_circuit.cost:
                        should_add = True
                        should_replace = True
                elif current_tech_id is None:
                    should_add = True

                if not should_add:
                    continue
                
                # Add to tech pool
                circuit.tech_id = tech_pool.next_id
                tech_pool.technologies[circuit.tech_id] = circuit
                tech_pool.best_matches[best_match_func] = (best_match_percentage, circuit.tech_id)
                tech_pool.next_id += 1
                
                # Track technology history
                if best_match_func not in tech_pool.function_history:
                    tech_pool.function_history[best_match_func] = []
                tech_pool.function_history[best_match_func].append((circuit.tech_id, circuit.cost, generation, best_match_percentage))
                
                # Log new technology to file
                append_technology_to_log(tech_filename, best_match_func, circuit, generation, best_match_percentage)
                
                # Check for 100% match
                if best_match_percentage == 1.0 and best_match_func not in matched_functions:
                    print(f"🎯 NEW 100% MATCH! Function: {best_match_func} (Tech #{circuit.tech_id})")
                    matched_functions.add(best_match_func)
                
                # Handle replacement
                if should_replace and current_tech_id is not None:
                    old_circuit = tech_pool.technologies[current_tech_id]
                    
                    # Try to replace old technology in all circuits that use it
                    if can_replace_technology(current_tech_id, circuit.tech_id, tech_pool):
                        # This replaces the technology in all dependent circuits
                        replace_technology_in_pool(current_tech_id, circuit.tech_id, tech_pool)
                        
                        # Now check again if the old technology is still used
                        # (it might still be used if replacement wasn't beneficial in some circuits)
                        if not is_technology_used(current_tech_id, tech_pool):
                            tech_pool.archived[current_tech_id] = old_circuit
                            del tech_pool.technologies[current_tech_id]
                    # If can_replace_technology returns false, the old technology stays in the pool
                    # because at least one circuit still needs it
            
            # Mutation phase - mutate all technologies below 100% match
            if ENABLE_MUTATION and len(tech_pool.technologies) > 0:
                mutated_circuits = []
                
                # Find all technologies below 100% match
                for func_name, (match_percentage, tech_id) in tech_pool.best_matches.items():
                    if tech_id and tech_id in tech_pool.technologies and match_percentage < 1.0:
                        original_circuit = tech_pool.technologies[tech_id]
                        
                        # Check if circuit can be mutated (all referenced technologies must exist)
                        parsed_data = parse_genome(original_circuit, tech_pool)
                        can_mutate = True
                        for ref_tech_id in parsed_data['tech_ids_used']:
                            if ref_tech_id not in PRIMITIVES and ref_tech_id not in tech_pool.technologies:
                                can_mutate = False
                                break
                        
                        if not can_mutate:
                            continue  # Skip this circuit as it references archived technologies
                        
                        # Generate mutated version
                        mutated_circuit = mutate_circuit(original_circuit, tech_pool, MUTATION_CONNECTIONS)
                        
                        # Evaluate mutated circuit using bitwise operations
                        match_percentage_mut, truth_table_mut = evaluate_circuit_progressive_bitwise(
                            mutated_circuit, func_name, tech_pool, LAZY_EVAL_SAMPLES, BITSET_CACHE
                        )
                        
                        # If mutation improved the circuit, prepare it for addition
                        if match_percentage_mut >= MATCH_THRESHOLD and truth_table_mut is not None:
                            mutated_circuit.truth_table = truth_table_mut
                            mutated_circuit.cost = calculate_circuit_cost(mutated_circuit, tech_pool)
                            mutated_circuit.best_match_func = func_name
                            mutated_circuit.best_match_percentage = match_percentage_mut
                            
                            # Check if it's better than current
                            if (match_percentage_mut > match_percentage or 
                                (match_percentage_mut == match_percentage and mutated_circuit.cost < original_circuit.cost)):
                                mutated_circuits.append(mutated_circuit)
                
                # Process successful mutations
                for circuit in mutated_circuits:
                    best_match_func = circuit.best_match_func
                    best_match_percentage = circuit.best_match_percentage
                    current_best = tech_pool.best_matches.get(best_match_func, (0.0, None))
                    current_percentage, current_tech_id = current_best
                    
                    # Add mutated circuit to tech pool
                    circuit.tech_id = tech_pool.next_id
                    tech_pool.technologies[circuit.tech_id] = circuit
                    tech_pool.best_matches[best_match_func] = (best_match_percentage, circuit.tech_id)
                    tech_pool.next_id += 1
                    
                    # Track technology history
                    if best_match_func not in tech_pool.function_history:
                        tech_pool.function_history[best_match_func] = []
                    tech_pool.function_history[best_match_func].append((circuit.tech_id, circuit.cost, generation, best_match_percentage))
                    
                    # Print mutation success immediately
                    print(f"✨ Mutation improved {best_match_func}: {current_percentage*100:.1f}% → {best_match_percentage*100:.1f}% (Tech #{circuit.tech_id}, Cost: {circuit.cost})")
                    
                    # Log new technology to file (without duplicate printing)
                    append_technology_to_log(tech_filename, best_match_func, circuit, generation, best_match_percentage, print_new_tech=False)
                    
                    # Check for 100% match
                    if best_match_percentage == 1.0 and best_match_func not in matched_functions:
                        print(f"🎯 NEW 100% MATCH via mutation! Function: {best_match_func} (Tech #{circuit.tech_id})")
                        matched_functions.add(best_match_func)
                    
                    # Handle replacement of old technology
                    if current_tech_id is not None and current_tech_id != circuit.tech_id:
                        old_circuit = tech_pool.technologies[current_tech_id]
                        
                        # Try to replace old technology in all circuits that use it
                        if can_replace_technology(current_tech_id, circuit.tech_id, tech_pool):
                            # This replaces the technology in all dependent circuits
                            replace_technology_in_pool(current_tech_id, circuit.tech_id, tech_pool)
                            
                            # Now check again if the old technology is still used
                            # (it might still be used if replacement wasn't beneficial in some circuits)
                            if not is_technology_used(current_tech_id, tech_pool):
                                tech_pool.archived[current_tech_id] = old_circuit
                                del tech_pool.technologies[current_tech_id]
                        # If can_replace_technology returns false, the old technology stays in the pool
                        # because at least one circuit still needs it
            
            # Update all technology costs
            for tech_id, circuit in tech_pool.technologies.items():
                circuit.cost = calculate_circuit_cost(circuit, tech_pool)
            
            # Log generation data at specified intervals
            if generation % LOG_INTERVAL == 0:
                log_generation_data(csv_filename, generation, tech_pool)
                # Flush log batch at same intervals as CSV logging
                flush_log_batch()
            
            # Print status
            if generation % TERMINAL_PRINT_INTERVAL == 0:
                runtime = time.time() - start_time
                matched_100_percent = len(matched_functions)
                print(f"Gen {generation:6d} | Tech Pool: {len(tech_pool.technologies):4d} | "
                    f"Archived: {len(tech_pool.archived):4d} | 100% Matches: {matched_100_percent:2d} | "
                    f"Runtime: {runtime:.1f}s")
    
    # Final logging
    log_generation_data(csv_filename, num_generations, tech_pool)
    # Flush any remaining log entries
    flush_log_batch()
    log_final_target_functions(tech_filename, tech_pool)
    
    # Final summary
    runtime = time.time() - start_time
    print("\n" + "=" * 60)
    print("EVOLUTION COMPLETE")
    print(f"Total runtime: {runtime:.2f} seconds")
    print(f"Final tech pool size: {len(tech_pool.technologies)}")
    print(f"Archived technologies: {len(tech_pool.archived)}")
    print(f"Functions with 100% match: {len(matched_functions)}")
    print("\nMatched functions:")
    for func_name in matched_functions:
        match_data = tech_pool.best_matches.get(func_name)
        if match_data:
            percentage, tech_id = match_data
            if tech_id in tech_pool.technologies:
                cost = tech_pool.technologies[tech_id].cost
            elif tech_id in tech_pool.archived:
                cost = tech_pool.archived[tech_id].cost
            else:
                cost = "Unknown"
            print(f"  {func_name}: {percentage*100:.1f}% (Tech #{tech_id}, Cost: {cost})")
    
    print(f"\nLogs saved to:")
    print(f"  - {csv_filename}")
    print(f"  - {tech_filename}")

if __name__ == "__main__":
    main()
