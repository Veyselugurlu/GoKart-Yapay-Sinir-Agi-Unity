using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEngine;

public class ANN{

	public int numInputs;
	public int numOutputs;
	public int numHidden;
	public int numNPerHidden;
	public double alpha;
	List<Layer> layers = new List<Layer>();

	// Experiment switch: the update rule of the earlier course version (sigmoid derivative y(1-y),
	// output weights changed with the raw error, weights changed while later gradients are still being computed).
	public static bool legacyUpdate = false;

	public ANN(int nI, int nO, int nH, int nPH, double a)
	{
		numInputs = nI;
		numOutputs = nO;
		numHidden = nH;
		numNPerHidden = nPH;
		alpha = a;

		if(numHidden > 0)
		{
			layers.Add(new Layer(numNPerHidden, numInputs));

			for(int i = 0; i < numHidden-1; i++)
			{
				layers.Add(new Layer(numNPerHidden, numNPerHidden));
			}

			layers.Add(new Layer(numOutputs, numNPerHidden));
		}
		else
		{
			layers.Add(new Layer(numOutputs, numInputs));
		}
	}

	// Number of weights and biases, e.g. 10x(5+1) + 2x(10+1) = 82 for the go-kart network
	public int ParameterCount => layers.Sum(l => l.neurons.Sum(n => n.weights.Count + 1));

	public List<double> Train(List<double> inputValues, List<double> desiredOutput)
	{
		List<double> outputValues = CalcOutput(inputValues);
		UpdateWeights(outputValues, desiredOutput);
		return outputValues;
	}

	// Prediction only: the weights do not change
	public List<double> CalcOutput(List<double> inputValues)
	{
		List<double> inputs;
		List<double> outputValues = new List<double>();

		if(inputValues.Count != numInputs)
		{
			Debug.LogError("ERROR: Number of Inputs must be " + numInputs);
			return outputValues;
		}

		inputs = new List<double>(inputValues);
		for(int i = 0; i < numHidden + 1; i++)
		{
			if(i > 0)
			{
				inputs = new List<double>(outputValues);
			}
			outputValues.Clear();

			for(int j = 0; j < layers[i].numNeurons; j++)
			{
				Neuron n = layers[i].neurons[j];
				double N = 0;
				n.inputs.Clear();

				for(int k = 0; k < n.numInputs; k++)
				{
					n.inputs.Add(inputs[k]);
					N += n.weights[k] * inputs[k];
				}

				N -= n.bias;
				n.output = (i == numHidden) ? ActivationFunctionO(N) : ActivationFunction(N);
				outputValues.Add(n.output);
			}
		}
		return outputValues;
	}

	// Signature of the earlier version, kept for compatibility
	public List<double> CalcOutput(List<double> inputValues, List<double> desiredOutput)
	{
		return CalcOutput(inputValues);
	}

	// Lossless, culture independent: "R" keeps every digit and the decimal mark is always '.'
	public string PrintWeights()
	{
		var values = new List<double>();
		foreach(Layer l in layers)
			foreach(Neuron n in l.neurons)
			{
				values.AddRange(n.weights);
				values.Add(n.bias);
			}
		return string.Join(",", values.Select(v => v.ToString("R", CultureInfo.InvariantCulture)));
	}

	// Same order as PrintWeights. A string with the wrong number of values or a non-finite value is rejected.
	public void LoadWeights(string weightStr)
	{
		if(string.IsNullOrWhiteSpace(weightStr))
			throw new InvalidDataException("Empty weight string");
		string[] weightValues = weightStr.Trim().TrimEnd(',').Split(',');
		if(weightValues.Length != ParameterCount)
			throw new InvalidDataException($"Expected {ParameterCount} weights, found {weightValues.Length}");

		var parsed = new double[weightValues.Length];
		for(int i = 0; i < weightValues.Length; i++)
		{
			if(!double.TryParse(weightValues[i], NumberStyles.Float, CultureInfo.InvariantCulture, out parsed[i]) ||
			   double.IsNaN(parsed[i]) || double.IsInfinity(parsed[i]))
				throw new InvalidDataException($"Weight {i} is not a finite number: '{weightValues[i]}'");
		}

		int w = 0;
		foreach(Layer l in layers)
		{
			foreach(Neuron n in l.neurons)
			{
				for(int i = 0; i < n.weights.Count; i++)
					n.weights[i] = parsed[w++];
				n.bias = parsed[w++];
			}
		}
	}

	void UpdateWeights(List<double> outputs, List<double> desiredOutput)
	{
		if(legacyUpdate)
		{
			LegacyUpdateWeights(outputs, desiredOutput);
			return;
		}

		// Pass 1: every gradient, from the output layer back to the first hidden layer.
		// tanh(z) = y  ->  dy/dz = 1 - y^2
		for(int i = numHidden; i >= 0; i--)
		{
			for(int j = 0; j < layers[i].numNeurons; j++)
			{
				Neuron n = layers[i].neurons[j];
				double error;
				if(i == numHidden)
				{
					error = desiredOutput[j] - outputs[j];
				}
				else
				{
					error = 0;
					foreach(Neuron next in layers[i+1].neurons)
						error += next.errorGradient * next.weights[j];
				}
				n.errorGradient = (1 - n.output * n.output) * error;
			}
		}

		// Pass 2: every weight. The bias is subtracted in CalcOutput, so its update has the opposite sign.
		foreach(Layer l in layers)
		{
			foreach(Neuron n in l.neurons)
			{
				for(int k = 0; k < n.numInputs; k++)
					n.weights[k] += alpha * n.inputs[k] * n.errorGradient;
				n.bias -= alpha * n.errorGradient;
			}
		}
	}

	// The earlier update rule, unchanged, for the comparison experiment
	void LegacyUpdateWeights(List<double> outputs, List<double> desiredOutput)
	{
		double error;
		for(int i = numHidden; i >= 0; i--)
		{
			for(int j = 0; j < layers[i].numNeurons; j++)
			{
				if(i == numHidden)
				{
					error = desiredOutput[j] - outputs[j];
					layers[i].neurons[j].errorGradient = outputs[j] * (1-outputs[j]) * error;
				}
				else
				{
					layers[i].neurons[j].errorGradient = layers[i].neurons[j].output * (1-layers[i].neurons[j].output);
					double errorGradSum = 0;
					for(int p = 0; p < layers[i+1].numNeurons; p++)
					{
						errorGradSum += layers[i+1].neurons[p].errorGradient * layers[i+1].neurons[p].weights[j];
					}
					layers[i].neurons[j].errorGradient *= errorGradSum;
				}
				for(int k = 0; k < layers[i].neurons[j].numInputs; k++)
				{
					if(i == numHidden)
					{
						error = desiredOutput[j] - outputs[j];
						layers[i].neurons[j].weights[k] += alpha * layers[i].neurons[j].inputs[k] * error;
					}
					else
					{
						layers[i].neurons[j].weights[k] += alpha * layers[i].neurons[j].inputs[k] * layers[i].neurons[j].errorGradient;
					}
				}
				layers[i].neurons[j].bias += alpha * -1 * layers[i].neurons[j].errorGradient;
			}
		}
	}

	double ActivationFunction(double value)
	{
		return TanH(value);
	}

	double ActivationFunctionO(double value)
	{
		return TanH(value);
	}

	double TanH(double value)
	{
		double k = (double) System.Math.Exp(-2*value);
		return 2 / (1.0f + k) - 1;
	}

	double ReLu(double value)
	{
		if(value > 0) return value;
		else return 0;
	}

	double LeakyReLu(double value)
	{
		if(value < 0) return 0.01*value;
		else return value;
	}

	double Sigmoid(double value)
	{
		double k = (double) System.Math.Exp(value);
		return k / (1.0f + k);
	}
}
