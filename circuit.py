# Circuit representation and operations for digital circuit evolution
import random
import itertools
from typing import Dict, List, Tuple, Optional, Set, Any, Union
from config import PRIMITIVES, MUTATION_CONNECTIONS


class Circuit:
    """Represents a digital circuit with CGP (Cartesian Genetic Programming) genome"""
    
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
    """Manages evolved technologies and their relationships"""
    
    def __init__(self):
        self.technologies: Dict[int, Circuit] = {}  # tech_id -> Circuit
        self.archived: Dict[int, Circuit] = {}  # tech_id -> Circuit
        self.next_id: int = 1
        self.function_map: Dict[Tuple[int, int], Dict[str, int]] = {}  # (inputs, outputs) -> {func_name: tech_id}
        self.best_matches: Dict[str, Tuple[float, Optional[int]]] = {}  # func_name -> (match_percentage, tech_id)
        self.function_history: Dict[str, List[Tuple[int, int, int, float]]] = {}  # func_name -> [(tech_id, cost, generation, match_percentage)]


# Circuit utility functions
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
    """Calculate total primitive cost of a circuit recursively"""
    if circuit.tech_id == 0:  # NAND primitive
        return 1
    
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
    
    return total_cost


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
    from config import COMPONENT_RANGE_MIN, COMPONENT_RANGE_MAX
    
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
        from target_functions import TARGET_FUNCTIONS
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