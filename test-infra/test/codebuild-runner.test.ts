import * as cdk from 'aws-cdk-lib';
import { Template, Match } from 'aws-cdk-lib/assertions';
import { CodeBuildRunnerStack } from '../lib/stacks/codebuild-runner-stack';

const CONNECTION_ARN = 'arn:aws:codeconnections:us-east-2:123456789012:connection/abc';

function synth(allowedActorIds?: string[], macos?: boolean): Template {
  const stack = new CodeBuildRunnerStack(new cdk.App(), 'Runner', {
    env: { account: '123456789012', region: 'us-east-2' },
    connectionArn: CONNECTION_ARN,
    repositoryUrl: 'https://github.com/example/harness-sdk',
    projectName: 'runner',
    allowedActorIds,
    macos,
  });
  return Template.fromStack(stack);
}

test('creates a runner project on the given connection with no host kernel and no connection resource', () => {
  const template = synth(['111', '222']);

  template.resourceCountIs('AWS::CodeConnections::Connection', 0);
  template.hasResourceProperties('AWS::CodeBuild::Project', {
    Name: 'runner',
    Source: {
      Type: 'GITHUB',
      Location: 'https://github.com/example/harness-sdk',
      Auth: { Type: 'CODECONNECTIONS', Resource: CONNECTION_ARN },
      BuildSpec: Match.stringLikeRegexp('^version: "0.2"\\nrun-as: runner\\n'),
    },
    Environment: Match.objectLike({ Image: 'aws/codebuild/standard:8.0', HostKernel: Match.absent() }),
    Triggers: {
      Webhook: true,
      BuildType: 'BUILD',
      FilterGroups: [
        [
          { Type: 'EVENT', Pattern: 'WORKFLOW_JOB_QUEUED' },
          { Type: 'ACTOR_ACCOUNT_ID', Pattern: '^(111|222)$' },
        ],
      ],
    },
  });
  template.hasResourceProperties('AWS::IAM::Role', {
    Policies: [
      {
        PolicyName: 'Runner',
        PolicyDocument: {
          Statement: Match.arrayWith([
            Match.objectLike({
              Action: ['codeconnections:GetConnection', 'codeconnections:GetConnectionToken'],
              Resource: CONNECTION_ARN,
            }),
          ]),
        },
      },
    ],
  });
});

test('runs a macOS project on its own one-instance fleet as a runner user it creates', () => {
  const macos = synth(undefined, true);
  macos.hasResourceProperties('AWS::CodeBuild::Fleet', { Name: 'runner-fleet-2', EnvironmentType: 'MAC_ARM', BaseCapacity: 1 });
  macos.hasResourceProperties('AWS::CodeBuild::Project', {
    Source: Match.objectLike({ BuildSpec: Match.stringLikeRegexp('run-as: runner\\n[\\s\\S]*HOME: /Users/runner') }),
    Environment: Match.objectLike({ Type: 'MAC_ARM', Fleet: { FleetArn: Match.anyValue() } }),
  });
  synth().resourceCountIs('AWS::CodeBuild::Fleet', 0);
});

test('adds a Windows EC2 project with the long-path buildspec next to the Linux one', () => {
  const template = synth();
  template.resourceCountIs('AWS::CodeBuild::Project', 2);
  template.resourceCountIs('AWS::IAM::Role', 1);
  template.hasResourceProperties('AWS::CodeBuild::Project', {
    Name: 'runner-windows',
    Source: Match.objectLike({ BuildSpec: Match.stringLikeRegexp('core.longpaths true[\\s\\S]*LongPathsEnabled') }),
    Environment: Match.objectLike({ Type: 'WINDOWS_EC2', Image: 'aws/codebuild/ami/windows-base:2022' }),
  });
});

test('omits the actor filter when no actors are given', () => {
  synth().hasResourceProperties('AWS::CodeBuild::Project', {
    Triggers: Match.objectLike({ FilterGroups: [[{ Type: 'EVENT', Pattern: 'WORKFLOW_JOB_QUEUED' }]] }),
  });
});
